**Linear Projections for Queries, Keys, and Values ($\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$)** represent Steps 10 and 11 in the Transformer pipeline.

Once a token's vector has been normalized, it is ready to enter the heart of the **Self-Attention** mechanism. Before the model can figure out how words relate to one another, it creates three specialized versions of every token vector: the **Query ($\mathbf{Q}$)**, the **Key ($\mathbf{K}$)**, and the **Value ($\mathbf{V}$)**.

### 1. The Everyday Analogy: Searching a Digital Library

To understand why an AI creates three separate vectors for a single word, imagine how you search for a video on a streaming platform:

1. **The Query ($\mathbf{Q}$):** What you type into the search bar (_"funny cat videos"_). It represents what a word is currently looking for.
    
2. **The Key ($\mathbf{K}$):** The title tags and keywords attached to every video in the library (_"cats"_, _"pets"_, _"comedy"_). It represents what information a word holds so other words can find it.
    
3. **The Value ($\mathbf{V}$):** The actual video content itself. Once your query matches a video's key, you watch the actual video content. It represents the actual meaning or message the word will pass along.
    

In an LLM, every single token simultaneously acts as a **seeker** (Query), a **candidate match** (Key), and a **content provider** (Value).

### 2. The Math & Logic: Trainable Weight Matrices

How does a single token vector turn into three different vectors? It is multiplied by three separate **Weight Matrices** ($\mathbf{W_Q}$, $\mathbf{W_K}$, $\mathbf{W_V}$).

These matrices are massive grids of numbers that the model learns during its training phase. They act like lenses, filtering the original token vector to highlight different aspects of its meaning.

#### The Mathematical Formulas:

Let $x$ be the normalized input vector for a token (with hidden dimension $d$). To create $\mathbf{Q}$, $\mathbf{K}$, and $\mathbf{V}$, the model performs matrix multiplication:

$$Q = x \cdot W_Q$$

$$K = x \cdot W_K$$

$$V = x \cdot W_V$$

- **$W_Q$ (Query Weight Matrix):** Transforms the input vector into a "search query" orientation.
    
- **$W_K$ (Key Weight Matrix):** Transforms the input vector into a "matching tag" orientation.
    
- **$W_V$ (Value Weight Matrix):** Transforms the input vector into a "raw content" orientation.
    

### 3. Python Code Implementation (PyTorch)

Here is how linear projections are implemented using standard PyTorch linear layers (`nn.Linear`):

Python

```python
import torch
import torch.nn as nn

# Parameters
batch_size = 1
seq_len = 3      # 3 tokens in our sentence
d_model = 4096   # Hidden dimension size

# Simulated normalized token vectors (from Step 9)
x = torch.randn(batch_size, seq_len, d_model)

# Define the three linear projection layers (weights initialized randomly, updated during training)
# bias=False is commonly used in modern LLMs for Q, K, V projections
W_q = nn.Linear(d_model, d_model, bias=False)
W_k = nn.Linear(d_model, d_model, bias=False)
W_v = nn.Linear(d_model, d_model, bias=False)

# Project the input vector into Q, K, and V
Q = W_q(x)
K = W_k(x)
V = W_v(x)

print(f"Input tensor shape: {x.shape}")
print(f"Query (Q) shape:    {Q.shape}")
print(f"Key (K) shape:      {K.shape}")
print(f"Value (V) shape:    {V.shape}")
# Output: All shapes remain [1, 3, 4096], but each tensor now holds a specialized represe
```