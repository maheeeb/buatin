'''
Bigram model is a simple probabilistic language model that predicts the next word in a sequence based on the previous word. It uses the frequency of word pairs (bigrams) in a given text corpus to estimate the probability of a word following another word.
This implementation meant to generate samples from a given text corpus using bigram model. The corpus is a list of names, and the model will generate new names based on the patterns learned from the input names.

How to use:
1. prepare a text file containing a list of names.
2. run bigram.py --input nama.txt --output nama_bigrams.txt --num_samples 10

'''

import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--input', help='Input file containing a list of names')
parser.add_argument('--output', help='Output file to save the generated names')
parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to generate')
parser.add_argument('--seed', type=int, default=42178943266, help='Random seed for reproducibility')
args = parser.parse_args()

# Read the input file and prepare the data
with open(args.input, 'r') as f:
    names = f.read().splitlines()

# Remove any empty strings from the list of names and remove dots from names
names = [name.replace(".", "") for name in names if name.strip()]

# Create a vocabulary of unique characters
all_names = ''.join(names)
vocabs = sorted(list(set(all_names)))

# Create mappings from characters to indices and vice versa
stoi = {ch: i + 1 for i, ch in enumerate(vocabs)}
stoi["."] = 0  # Add a special character for the end of a name
itos = {i: ch for ch, i in stoi.items()}
vocab_size = len(itos)

# Create a bigram matrix to store the counts of character pairs
bigram_matrix = torch.zeros((vocab_size, vocab_size), dtype=torch.int32)

# Populate the bigram matrix with counts of character pairs
for name in names:
    name = "." + name + "."  # Add start and end tokens
    for ch1, ch2 in zip(name, name[1:]):
        bigram_matrix[stoi[ch1], stoi[ch2]] += 1

# Convert counts to probabilities
bigram_matrix = bigram_matrix.float()
bigram_matrix /= bigram_matrix.sum(dim=1, keepdim=True)

# Generate samples using the bigram model
g = torch.Generator().manual_seed(args.seed)
generated_names = []
for _ in range(args.num_samples):
    name = []
    ch = "."
    while True:
        ix = torch.multinomial(bigram_matrix[stoi[ch]], num_samples=1, generator=g).item()
        ch = itos[ix]
        if ch == ".":
            break
        name.append(ch)
    generated_names.append("".join(name))

# Save the generated names to the output file
with open(args.output, 'w') as f:
    for name in generated_names:
        f.write(name + "\n")

if __name__ == "__main__":
    print(f"Generated {args.num_samples} names and saved to {args.output}")




