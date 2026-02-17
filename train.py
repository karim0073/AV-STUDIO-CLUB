import torch
from model import MiniGPT, block_size

# 1. Device detection for Mac
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Using device: {device}")

# 2. Load and process data
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_int = { ch:i for i,ch in enumerate(chars) }
int_to_char = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [char_to_int[c] for c in s]

data = torch.tensor(encode(text), dtype=torch.long)

# 3. Model setup
model = MiniGPT(vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# 4. Training Loop
print("Training started...")
for steps in range(2000):
    # Get a random batch of data
    ix = torch.randint(len(data) - block_size, (32,))
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)

    # Train
    logits, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if steps % 500 == 0:
        print(f"Step {steps}: Loss {loss.item():.4f}")

# 5. Save the weights
checkpoint = {
    'model_state': model.state_dict(),
    'chars': chars,
    'vocab_size': vocab_size
}
torch.save(checkpoint, 'model_weights.pt')
print("Model saved to model_weights.pt")