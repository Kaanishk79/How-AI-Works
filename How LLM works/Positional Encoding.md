**Positional Encoding** (and its modern evolution, **RoPE**) is Step 7 in the pipeline.

To understand why this step is mandatory, we have to look at a major limitation of the Transformer architecture: **it processes all tokens simultaneously (in parallel).**

Unlike older AI models that read sentences word-by-word like a human scanning a book, a Transformer swallows the entire sentence all at once. While this makes training lightning-fast on GPUs, it creates a massive problem: **the model has zero concept of word order.**

To the model, the sentence `"The cat chased the mouse"` and `"The mouse chased the cat"` look like the exact same collection of math vectors mixed together in a bag unless we explicitly stamp a position number onto each word.

### Part 1: Classic Sinusoidal Positional Encoding

The original Transformer paper solved this by calculating a unique "position signal" using alternating **sine and cosine waves** and adding it directly to the word's embedding vector.

#### 1. The Logic & Analogy

Imagine giving every word a set of coordinates based on a collection of clocks ticking at different speeds:

- Fast clocks change their values quickly (good for telling adjacent words apart, like word 1 vs word 2).
    
- Slow clocks change their values slowly (good for keeping track of the overall structure across a long paragraph).
    

By combining multiple sine and cosine waves of different frequencies, every single position in a sentence gets a completely unique mathematical fingerprint.

#### 2. The Math

For a given token position $pos$ ($0, 1, 2, \dots$) and dimension index $i$ ($0, 1, 2, \dots, d$), the positional encoding value $PE$ is calculated as:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{\frac{2i}{d}}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{\frac{2i}{d}}}\right)$$

- **What happens next?** This resulting positional vector is literally _added_ to the word embedding vector:
    
    $$\text{Final Input Vector} = \text{Embedding Vector} + \text{Positional Encoding}$$
    

#### 3. Python Code Implementation

Python

```python
import torch
import math

def get_positional_encoding(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    
    # Calculate frequency divider terms
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    
    # Apply sine to even columns, cosine to odd columns
    pe[:, 0::2] = torch.sin(pos * div_term)
    pe[:, 1::2] = torch.cos(pos * div_term)
    
    return pe

# Example: 3 tokens long sentence, embedding dimension of 4096
seq_len = 3
d_model = 4096
pe_matrix = get_positional_encoding(seq_len, d_model)

print(f"Positional encoding shape: {pe_matrix.shape}")
# Output: torch.Size([3, 4096]) -> A unique wave pattern vector for position 0, 1, and 2.
```

### Part 2: Modern RoPE (Rotary Position Embedding)

While classic sinusoidal encoding worked well, modern LLMs (like Llama 3, Mistral, and Gemma) use a superior technique invented in 2021 called **RoPE (Rotary Position Embedding)**.

#### 1. The Core Limitation of Addition

If you just _add_ position numbers to word embeddings, the model sometimes struggles to figure out the _relative distance_ between two words (e.g., knowing that word A is exactly 3 words away from word B regardless of where they sit in the sentence).

#### 2. The Logic of RoPE: Rotation Instead of Addition

Instead of adding numbers to a vector, **RoPE physically rotates the vector in a multi-dimensional space.**

- Imagine a clock hand. The word vector is the hand of the clock, and its position in the sentence dictates how many degrees the hand is rotated.
    
- When the attention mechanism later compares two words, the angle between their rotated vectors naturally encodes how far apart they are from each other!
    

#### 3. The Core Logic & Math

Instead of complex matrix multiplications, modern libraries implement RoPE using a clever mathematical trick discovered in the original paper.

For any vector pair $(x_1, x_2)$, rotating it by angle $m\theta$ can be computed efficiently as:

$$\begin{pmatrix} x_1 \\ x_2 \end{pmatrix} \otimes \begin{pmatrix} \cos m\theta \\ \cos m\theta \end{pmatrix} + \begin{pmatrix} -x_2 \\ x_1 \end{pmatrix} \otimes \begin{pmatrix} \sin m\theta \\ \sin m\theta \end{pmatrix}$$

Notice what this does:

1. It splits the embedding vector into two halves.
    
2. It takes the second half, negates it, and swaps its position with the first half (`rotate_half`).
    
3. It multiplies elements by precomputed **cosine** and **sine** values corresponding to the token's position $m$.
    

#### 4. Python Code Implementation

Here is how you write this exact transformation in PyTorch:

Python

```python
import torch

def rotate_half(x):
    """
    Splits the hidden dimension in half, negates the second half, 
    and swaps them: [x1, x2] -> [-x2, x1]
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_embedding(x, cos, sin):
    """
    Applies rotary position embedding to Query (Q) or Key (K) tensors.
    x: tensor of shape (batch, seq_len, num_heads, head_dim)
    cos, sin: precomputed frequency tensors
    """
    # Broadcast cos and sin to match x's shape and apply the rotation formula
    return (x * cos) + (rotate_half(x) * sin)

# --- EXAMPLE USAGE ---
# Let's simulate a Query tensor for 1 sequence, 3 tokens long, with 1 head and 64 head dimensions
batch_size = 1
seq_len = 3
num_heads = 1
head_dim = 64  # Must be an even number

q = torch.randn(batch_size, seq_len, num_heads, head_dim)

# 1. Precompute frequencies (theta) for each dimension pair
inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
t = torch.arange(seq_len, dtype=torch.float)
freqs = torch.outer(t, inv_freq) # Shape: [seq_len, head_dim / 2]

# Duplicate frequencies to match full head_dim for cosine and sine
emb = torch.cat((freqs, freqs), dim=-1)
cos = emb.cos().unsqueeze(0).unsqueeze(2) # Shape: [1, seq_len, 1, head_dim]
sin = emb.sin().unsqueeze(0).unsqueeze(2)

# 2. Apply RoPE to the Query tensor
q_rotated = apply_rotary_embedding(q, cos, sin)

print(f"Original Q shape: {q.shape}")
print(f"Rotated Q shape:  {q_rotated.shape}")
# Output: Both shapes are [1, 3, 1, 64], but the values inside are now rotation-aware!
```