import torch

# Device configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Hyperparameters
batch_size = 32
block_size = 64
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.2

# Dataset settings
data_url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
data_path = "data/input.txt"

# Checkpoint settings
checkpoint_dir = "checkpoints"
best_model_path = f"{checkpoint_dir}/best_model.pt"

# TensorBoard settings
log_dir = "logs"
