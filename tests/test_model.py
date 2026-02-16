import torch
import pytest
import config
from src.model import Head, MultiHeadAttention, FeedForward, Block, GPTLanguageModel

def test_head_shape():
    batch_size = 4
    head_size = 32
    x = torch.randn(batch_size, config.block_size, config.n_embd)
    head = Head(head_size)
    out = head(x)
    assert out.shape == (batch_size, config.block_size, head_size)

def test_multihead_attention_shape():
    batch_size = 4
    num_heads = 4
    head_size = 32
    x = torch.randn(batch_size, config.block_size, config.n_embd)
    mha = MultiHeadAttention(num_heads, head_size)
    out = mha(x)
    assert out.shape == (batch_size, config.block_size, config.n_embd)

def test_feedforward_shape():
    batch_size = 4
    x = torch.randn(batch_size, config.block_size, config.n_embd)
    ffwd = FeedForward(config.n_embd)
    out = ffwd(x)
    assert out.shape == (batch_size, config.block_size, config.n_embd)

def test_block_shape():
    batch_size = 4
    x = torch.randn(batch_size, config.block_size, config.n_embd)
    block = Block(config.n_embd, config.n_head)
    out = block(x)
    assert out.shape == (batch_size, config.block_size, config.n_embd)

def test_gpt_model_forward_shape():
    vocab_size = 65
    batch_size = 4
    x = torch.randint(0, vocab_size, (batch_size, config.block_size))
    y = torch.randint(0, vocab_size, (batch_size, config.block_size))
    model = GPTLanguageModel(vocab_size)

    logits, loss = model(x, y)
    # B*T = 4 * 64 = 256
    assert logits.shape == (256, vocab_size)
    assert loss is not None

def test_gpt_model_generate_shape():
    vocab_size = 65
    batch_size = 1
    x = torch.randint(0, vocab_size, (batch_size, 5))
    model = GPTLanguageModel(vocab_size)

    out = model.generate(x, max_new_tokens=10)
    assert out.shape == (batch_size, 15)
