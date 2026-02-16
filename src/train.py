import torch
import time
from torch.utils.tensorboard import SummaryWriter
import config
from src.model import GPTLanguageModel
from src.dataset import load_data, get_tokenizer, prepare_data, get_batch

def main():
    # Set seed for reproducibility
    torch.manual_seed(1337)

    # Load and prepare data
    text = load_data()
    encode, decode, vocab_size, stoi, itos = get_tokenizer(text)
    train_data, val_data = prepare_data(text, encode)

    # Initialize model
    model = GPTLanguageModel(vocab_size)
    m = model.to(config.device)
    print(f"Model parameters: {sum(p.numel() for p in m.parameters())/1e6:.2f}M")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # TensorBoard setup
    writer = SummaryWriter(log_dir=config.log_dir)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            data = train_data if split == 'train' else val_data
            losses = torch.zeros(config.eval_iters)
            for k in range(config.eval_iters):
                X, Y = get_batch(data, config.batch_size, config.block_size, config.device)
                logits, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    best_val_loss = float('inf')

    # Training loop
    start_time = time.time()
    total_tokens = 0

    for iter in range(config.max_iters):

        # every once in a while evaluate the loss on train and val sets
        if iter % config.eval_interval == 0 or iter == config.max_iters - 1:
            losses = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            writer.add_scalar('Loss/train', losses['train'], iter)
            writer.add_scalar('Loss/val', losses['val'], iter)

            # Save the best model
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                torch.save(model.state_dict(), config.best_model_path)
                print(f"New best model saved at step {iter} with val loss {best_val_loss:.4f}")

        # sample a batch of data
        xb, yb = get_batch(train_data, config.batch_size, config.block_size, config.device)

        # evaluate the loss
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Metrics
        total_tokens += config.batch_size * config.block_size
        if iter % 100 == 0 and iter > 0:
            end_time = time.time()
            elapsed_time = end_time - start_time
            tokens_per_sec = total_tokens / elapsed_time
            writer.add_scalar('Performance/TokensPerSec', tokens_per_sec, iter)
            writer.add_scalar('LearningRate', config.learning_rate, iter)

    writer.close()
    print("Training finished.")

if __name__ == "__main__":
    main()
