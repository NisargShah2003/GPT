'''This is a simple implementation of a GPT-like language model in PyTorch. 
It includes data loading, model definition, training loop, and text generation. 
The model is trained on a text file and can generate new text based on the learned patterns.'''

'''This code is based on the "minGPT" implementation by Andrej Karpathy, 
which is a minimalistic version of the GPT architecture.'''

import torch
import torch.nn as nn
import torch.nn.functional as F

# Configuration

class Config:
    batch_size = 64
    block_size = 256
    max_iters = 5000
    eval_interval = 500
    learning_rate = 3e-4
    eval_iters = 200
    n_embd = 384
    n_head = 6
    n_layer = 6
    dropout = 0.2
    device = "cuda" if torch.cuda.is_available() else "cpu"

cfg = Config()
torch.manual_seed(1337)

# Data Loading

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))
# print(f"Unique characters: {len(chars)}")

vocab_size = len(chars) #Different characters in the text

stoi = {ch: i for i, ch in enumerate(chars)} #String to integer mapping
itos = {i: ch for i, ch in enumerate(chars)} #Integer to string mapping

def encode(s): return [stoi[c] for c in s]
def decode(l): return "".join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]

def get_batch(split):
    '''Generate a batch of data for training or validation.
    Args:
        split (str): "train" or "val" to specify the dataset to use.
    Returns:
        x (torch.Tensor): Input batch of shape (batch_size, block_size).
        y (torch.Tensor): Target batch of shape (batch_size, block_size).
    '''
    
    dataset = train_data if split == "train" else val_data
    ix = torch.randint(len(dataset) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack([dataset[i:i+cfg.block_size] for i in ix])
    y = torch.stack([dataset[i+1:i+cfg.block_size+1] for i in ix])
    return x.to(cfg.device), y.to(cfg.device)

@torch.no_grad() #No gradient calculation during evaluation
def estimate_loss(model):
    '''Estimate the average loss on the training and validation datasets.'''

    model.eval()
    losses = {}
    for split in ["train", "val"]:
        loss_values = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            loss_values[k] = loss.item()
        losses[split] = loss_values.mean()
    model.train()
    return losses

# Model Components

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__() #To initialize the parent class (nn.Module)

        self.key = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.query = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.value = nn.Linear(cfg.n_embd, head_size, bias=False)

        #To create a lower triangular matrix that will be used to mask out future tokens in the attention mechanism
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        ) 

        self.dropout = nn.Dropout(cfg.dropout) #To prevent overfitting by randomly setting some attention weights to zero during training

    def forward(self, x):
        '''Compute the attention output for a single head.
        Args:
            x (torch.Tensor): Input tensor of shape (B, T, C).
        Returns:
            torch.Tensor: Output tensor of shape (B, T, head_size).
        '''
        
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        # k is transposed to align the dimensions for matrix multiplication with q.
        #The attention scores are scaled by the square root of the head size to prevent them from growing too large, 
        #which can lead to vanishing gradients during training.
        
        att = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5) 
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        v = self.value(x)
        return att @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads):
        super().__init__()

        head_size = cfg.n_embd // num_heads #To ensure that the total embedding dimension is preserved.
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd) 
        self.dropout = nn.Dropout(cfg.dropout) 

    def forward(self, x):
        '''Compute the multi-head attention output by concatenating the outputs of all heads.
        Args:            x (torch.Tensor): Input tensor of shape (B, T, C).
        Returns:            torch.Tensor: Output tensor of shape (B, T, C).
        '''

        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(), 
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention(cfg.n_head)
        self.ff = FeedForward()

        #To normalize the input to the attention and feedforward layers, which helps with training stability and convergence.
        self.ln1 = nn.LayerNorm(cfg.n_embd) 
        self.ln2 = nn.LayerNorm(cfg.n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x)) #Residual connection to help with gradient flow during training
        x = x + self.ff(self.ln2(x))
        return x


# GPT Model

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_emb = nn.Embedding(vocab_size, cfg.n_embd)

        #To learn positional embeddings that encode the position of each token in the input sequence, 
        # which is important for capturing the order of tokens.
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd) 

        self.blocks = nn.Sequential(*[Block() for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_emb(idx)
        pos_emb = self.pos_emb(torch.arange(T, device=cfg.device))
        x = tok_emb + pos_emb

        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            logits = logits.view(B * T, -1)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -cfg.block_size:]
            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)

        return idx


# Training

model = GPTLanguageModel().to(cfg.device)

print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

for step in range(cfg.max_iters):

    if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
        losses = estimate_loss(model)
        print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch("train")

    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Generation

context = torch.zeros((1, 1), dtype=torch.long, device=cfg.device)
generated = model.generate(context, max_new_tokens=500)
print(decode(generated[0].tolist()))