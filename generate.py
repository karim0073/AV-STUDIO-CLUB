import torch
from model import MiniGPT

device = 'mps' if torch.backends.mps.is_available() else 'cpu'

# Load the saved model data
checkpoint = torch.load('model_weights.pt', weights_only=False)
chars = checkpoint['chars']
vocab_size = checkpoint['vocab_size']

int_to_char = { i:ch for i,ch in enumerate(chars) }
decode = lambda l: ''.join([int_to_char[i] for i in l])

# Initialize model and load weights
model = MiniGPT(vocab_size).to(device)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# Generate!
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print("\n--- GENERATED TEXT ---")
print(decode(model.generate(context, max_new_tokens=200)[0].tolist()))