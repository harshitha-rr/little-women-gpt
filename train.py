"""Pretrain the tiny GPT on Little Women using next-character prediction."""
import time

import torch

from model import GPT, GPTConfig

# ---- settings ----
batch_size = 64
max_steps = 3000
eval_every = 250
learning_rate = 1e-3
device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(1337)

# ---- 1. load the book and turn characters into numbers ----
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]  # 90% to learn from, 10% to check on
print(f"{len(text):,} characters, {len(chars)} unique")

# ---- 2. build the model with random weights ----
config = GPTConfig(vocab_size=len(chars))
model = GPT(config).to(device)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters, training on {device}")
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)


def get_batch(split):
    """Grab random chunks of text. y is x shifted by one: the 'next character' answers."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - config.block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + config.block_size] for i in ix])
    y = torch.stack([d[i + 1:i + config.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = [model(*get_batch(split))[1].item() for _ in range(50)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


# ---- 3. training loop ----
start = time.time()
for step in range(max_steps + 1):
    if step % eval_every == 0:
        l = estimate_loss()
        print(f"step {step:5d} | train loss {l['train']:.3f} | val loss {l['val']:.3f} | {time.time() - start:.0f}s")

    x, y = get_batch("train")
    _, loss = model(x, y)       # guess the next characters, measure how wrong
    optimizer.zero_grad()
    loss.backward()             # work out how to adjust every weight
    optimizer.step()            # adjust them a little

# ---- 4. save everything the demo needs ----
torch.save({"model": model.state_dict(), "config": config, "chars": chars}, "little_women_gpt.pt")
print("saved little_women_gpt.pt")

model.eval()
sample = model.generate(torch.tensor([encode("Jo ")], device=device), 300)
print("\n--- sample ---\n" + decode(sample[0].tolist()))
