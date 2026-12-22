# Buatin

In Bahasa Indonesia, *buatin* means **"to make"**. This is a small repository for exploring language models from scratch, inspired by Andrej Karpathy's [`makemore`](https://github.com/karpathy/makemore).

## Status

- [x] Bigram character-level counting, smoothing, sampling, and CLI (`src/buatin/bigram.py`)
- [ ] Next: neural bigram / MLP character-level model

## Requirements

- Python >= 3.13
- [`uv`](https://docs.astral.sh/uv/)

## Setup

Clone the repository and sync dependencies into `.venv`:

```bash
uv sync
```

## Usage

```bash 
# Save sampled names to a file with a fixed seed
uv run -m buatin.bigram --input nama.txt --samples 50 --seed 42 --output test.txt

# Show all CLI options
uv run -m buatin.bigram --help
```
