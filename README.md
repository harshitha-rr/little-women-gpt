# Little Women GPT

A small GPT written in PyTorch and trained from scratch on one book, *Little Women*. No pretrained weights.

- **830,288 parameters:** 4 transformer blocks, 4 attention heads, 128-character context
- **Predicts one character at a time** from 80 possible characters
- **Trains in about 4.5 minutes** on a MacBook GPU

## Results

Loss on the 10% of the book it never trained on fell from 4.52 to 1.38 over 3,000 steps.

![Training and validation loss](docs/loss.png)

Sample for the prompt "Christmas":

> Christmas dead her gentleman when herself she hearts and made her
> cried to delight down and watched and fashion, got this looked and the drive
> to we do.

It learned spelling, punctuation and the rhythm of the book, but not meaning. That's expected at this size: it sees 128 characters at a time and has read one novel.

## Run it

```bash
pip install -r requirements.txt
python generate.py    # use the trained model
python train.py       # train it again
python -m unittest    # tests
```

## Files

| File | What it does |
|---|---|
| `model.py` | Attention, transformer blocks and text generation |
| `train.py` | Loads the book, trains and saves the model |
| `generate.py` | Type a prompt, get a continuation |
| `input.txt` | The book (public domain) |
