"""Live demo: type a prompt, the trained model continues it."""
import torch

from model import GPT

device = "mps" if torch.backends.mps.is_available() else "cpu"

# ---- load the trained model ----
ckpt = torch.load("little_women_gpt.pt", map_location=device, weights_only=False)
chars = ckpt["chars"]
stoi = {ch: i for i, ch in enumerate(chars)}
model = GPT(ckpt["config"]).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

print("Little Women GPT - type a prompt (or 'quit' to stop)\n")
while True:
    prompt = input("Prompt> ")
    if prompt.strip().lower() == "quit":
        break
    # drop any character the model never saw in the book
    ids = [stoi[c] for c in prompt if c in stoi] or [stoi["\n"]]
    out = model.generate(torch.tensor([ids], device=device), max_new_tokens=300)
    print("\n" + "".join(chars[i] for i in out[0].tolist()) + "\n" + "-" * 60 + "\n")
