**Attention Score Dot-Product** is Step 12 in the Transformer pipeline.

Up to this point, every token has been transformed into a **Query ($\mathbf{Q}$)** vector (what it is looking for) and a **Key ($\mathbf{K}$)** vector (what tags it holds). Now comes the core magic of AI: **calculating how strongly every word relates to every other word in the sentence.**

### 1. The Core Concept: Measuring Similarity

Imagine you have a list of search queries and a list of video tags. To figure out which video matches which query, you compare them to see how well they align.

In mathematics, the best tool for measuring how well two vectors point in the same direction is the **Dot-Product**.

- If two vectors point in a very similar direction (meaning the words are closely related, like `"dog"` and `"bark"`), their dot-product yields a **large positive number**.
    
- If two vectors point in completely different directions (meaning the words have nothing to do with each other, like `"quantum"` and `"sandwich"`), their dot-product yields a number close to zero or negative.
    

### 2. The Math: Multiplying Queries by Keys

To compare every token's Query with every token's Key across the entire sentence, the model performs matrix multiplication between the Query tensor ($\mathbf{Q}$) and the transposed Key tensor ($\mathbf{K}^T$).

#### The Formula:

$$\text{Raw Scores} = Q \cdot K^T$$

- **$\mathbf{Q}$ Shape:** `[Batch Size, Number of Heads, Sequence Length, Head Dimension]` (e.g., `[1, 32, 3, 128]`)
    
- **$\mathbf{K}^T$ Shape:** The Key tensor is **transposed** (flipped so its dimensions match up for multiplication): `[1, 32, 128, 3]`
    
- **Resulting Score Matrix Shape:** `[1, 32, 3, 3`]`
    

This resulting grid contains a raw score for every possible word pair combination. For a 3-word sentence (`"The cat sat"`), it creates a $3 \times 3$ grid measuring how much word 1 attends to word 1, word 1 to word 2, word 1 to word 3, and so on.

### 3. Step-by-Step Numerical Example

Imagine we have a tiny 2-dimensional vector space for two words: `"bank"` and `"river"`.

- **Query for "bank" ($Q$):** `[2.0, 1.0]`
    
- **Key for "river" ($K$):** `[1.8, 0.9]`
    
- **Key for "money" ($K$):** `[0.1, -1.5]`
    

Let's calculate the dot-product score between `"bank"` and `"river"`:

$$\text{Score} = (2.0 \times 1.8) + (1.0 \times 0.9) = 3.6 + 0.9 = 4.5$$

Now let's calculate the dot-product score between `"bank"` and `"money"`:

$$\text{Score} = (2.0 \times 0.1) + (1.0 \times -1.5) = 0.2 - 1.5 = -1.3$$

**The Result:** The score for `"bank"` $\rightarrow$ `"river"` is high (`4.5`), while `"bank"` $\rightarrow$ `"money"` is low (`-1.3`). The model now mathematically knows that in this specific context, `"bank"` is much closer to `"river"` than `"money"`.

### 4. Python Code Implementation (PyTorch)

Here is how this exact dot-product matrix multiplication is written in PyTorch:

Python

```python
import torch

batch_size = 1
num_heads = 32
seq_len = 3
head_dim = 128

# Simulated Query and Key tensors for multi-head attention
Q = torch.randn(batch_size, num_heads, seq_len, head_dim)
K = torch.randn(batch_size, num_heads, seq_len, head_dim)

# Calculate Attention Scores using matrix multiplication (.matmul)
# We transpose the last two dimensions of K (K.transpose(-2, -1)) so dimensions align
raw_scores = torch.matmul(Q, K.transpose(-2, -1))

print(f"Q shape: {Q.shape}")
print(f"K shape: {K.shape}")
print(f"Raw Attention Scores shape: {raw_scores.shape}")
# Output: torch.Size([1, 32, 3, 3]) -> A grid of relationship scores for every word pair!
```

### What Happens Next?

While raw dot-product scores tell us which words relate to each other, those numbers can sometimes grow dangerously large (especially when using high-dimensional vectors like 128). If numbers get too big, they break the next step (Softmax).

This brings us directly to **Step 13: Scaling** (dividing by the square root of the head dimension)!