import os
import sys
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import requests
from Levenshtein import distance
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator, vocab

# Suppress warnings
def warn(*args, **kwargs):
    pass
warnings.warn = warn
warnings.filterwarnings('ignore')

# Device for training
device = 'cuda' if torch.cuda.is_available() else 'cpu'
split = 'train'

# Training parameters
learning_rate = 3e-4
batch_size = 64
max_iters = 5000              # Maximum training iterations
eval_interval = 200            # Evaluate model every 'eval_interval' iterations
eval_iters = 100               # Approximate loss using 'eval_iters' batches

# Architecture parameters
max_vocab_size = 256           # Maximum vocabulary size
vocab_size = max_vocab_size    # Real vocabulary size
block_size = 16                # Context length for predictions
n_embd = 32                    # Embedding size
num_heads = 2                  # Number of heads in multi-headed attention
n_layer = 2                    # Number of transformer blocks
ff_scale_factor = 4            # Feedforward scaling
dropout = 0.0                  # Dropout rate

head_size = n_embd // num_heads
assert (num_heads * head_size) == n_embd

# -------------------- Plot function --------------------
def plot_embdings(my_embdings, name, vocab_obj):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Plot the data points
    ax.scatter(my_embdings[:,0], my_embdings[:,1], my_embdings[:,2])

    # Label the points
    for j, label in enumerate(name):
        i = vocab_obj.get_stoi()[label]
        ax.text(my_embdings[j,0], my_embdings[j,1], my_embdings[j,2], label)

    # Set axis labels
    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    ax.set_zlabel('Z Label')

    # Show the plot
    plt.show()

# -------------------- Test code --------------------
# Example tokens
tokens = ["a", "b", "c", "d", "e"]

# Random 3D embeddings
embeddings = torch.randn(len(tokens), 3)

# Minimal vocab object
vocab_obj = vocab({t: 1 for t in tokens})

# Plot embeddings
plot_embdings(embeddings, tokens, vocab_obj)