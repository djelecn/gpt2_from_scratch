from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import math


class CausalSelfAttention(nn.Module):

    def __init__(self, config):

        self.c_attn = nn.Embedding(config.embed_size, 3*config.embed_size)
        self.c_proj = nn.Embedding(config.embed_size, config.embed_size)
        self.n_head = config.num_heads
        self.embed_size = config.embed_size
        self.register_buffer('bias') = torch.tril(torch.ones(config.context_size, config.context_size)).view(
                                                    1, 1, config.context_size, config.context_size)
        
    def forward(self, x):

        B, T, C = x.shape()

        assert (self.embed_size % self.n_heads == 0)

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.embed_size)

        q = q.view(B, T, self.n_heads, C//self.n_heads).transpose(1, 2)
        k = k.view(B, T, self.n_heads, C//self.n_heads).transpose(1, 2)
        v = v.view(B, T, self.n_heads, C//self.n_heads).transpose(1, 2)

        attn = q @ k.transpose(-2, -1) * 1/ math.sqrt(k.size(-1))
        attn.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf') )
        F.softmax(attn, axis = 1, inplace = True)

        y = attn@v
        y = y.transpose(1, 2).contiguous().view(B,T,C)
        y = self.c_proj(y)

        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.embed_size, 4*config.embed_size)
        self.gelu = nn.GELU(approximate = "tanh")
        self.c_proj = nn.Linear(4*config.embed_size, config.embed_size)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.ln1 = nn.LayerNorm(config.embed_size)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.embed_size)
        self.mlp = MLP(config)
    
    def forward(self, x):

        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


@dataclass
class Gpt2Config:
    vocab_size = 64#50257,
    embed_size = 32#768,
    context_size = 256#1024,
    num_layers = 6,
    num_heads = 6


class GPT2(nn.Module):

    def __init__(self, config):
        super().__init()

        self.config  = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.embed_size),
            pte = nn.Embedding(config.context_size, config.embed_size),
            h = nn.ModuleList(Block(config) for _ in range (config.num_layers)),
            ln_f = nn.LayerNorm(config.embed_size)
        ))
        self.lm_head = nn.Linear(config.embed_size, config.vocab_size)

    def forward(self, x):
        x = self.transformer(x)
        x = self.lm_head(x)

        return x

