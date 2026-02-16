import torch
import config
from src.model import GPTLanguageModel
from src.dataset import load_data, get_tokenizer

def generate_text(prompt, max_new_tokens=500):
    text = load_data()
    encode, decode, vocab_size, stoi, itos = get_tokenizer(text)

    model = GPTLanguageModel(vocab_size)
    try:
        model.load_state_dict(torch.load(config.best_model_path, map_location=config.device))
        print(f"Loaded model from {config.best_model_path}")
    except FileNotFoundError:
        print("No checkpoint found, using uninitialized model.")

    model.to(config.device)
    model.eval()

    # Encode prompt
    start_ids = encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=config.device)[None, ...] # (1, T)

    # Generate
    y = model.generate(x, max_new_tokens)
    return decode(y[0].tolist())

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="\n")
    parser.add_argument("--max_tokens", type=int, default=500)
    args = parser.parse_args()

    print(generate_text(args.prompt, args.max_tokens))
