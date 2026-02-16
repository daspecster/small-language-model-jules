import os
import requests
import torch
import config

def download_data():
    if not os.path.exists(config.data_path):
        print(f"Downloading dataset from {config.data_url}...")
        os.makedirs(os.path.dirname(config.data_path), exist_ok=True)
        response = requests.get(config.data_url)
        with open(config.data_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print("Download complete.")
    else:
        print("Dataset already exists.")

def load_data():
    download_data()
    with open(config.data_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text

def get_tokenizer(text):
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = { ch:i for i,ch in enumerate(chars) }
    itos = { i:ch for i,ch in enumerate(chars) }
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
    return encode, decode, vocab_size, stoi, itos

def prepare_data(text, encode):
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    return train_data, val_data

def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

if __name__ == "__main__":
    text = load_data()
    print(f"Length of dataset in characters: {len(text)}")
    encode, decode, vocab_size, stoi, itos = get_tokenizer(text)
    print(f"Vocab size: {vocab_size}")
    train_data, val_data = prepare_data(text, encode)
    print(f"Train data size: {len(train_data)}")
    print(f"Val data size: {len(val_data)}")

    x, y = get_batch(train_data, config.batch_size, config.block_size, config.device)
    print(f"Inputs shape: {x.shape}")
    print(f"Targets shape: {y.shape}")
