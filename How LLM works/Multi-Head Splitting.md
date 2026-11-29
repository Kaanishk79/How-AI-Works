**Multi-Head Splitting** is the crucial step right after creating your Queries ($\mathbf{Q}$), Keys ($\mathbf{K}$), and Values ($\mathbf{V}$).

To understand why this step exists, imagine you are reading a complex sentence like:

> _"The animal didn't cross the street because it was too tired."_

If an AI only had _one_ way of looking at this sentence (a single attention engine), it would struggle. One part of the model needs to figure out what the word `"it"` refers to (the animal), while another part needs to figure out why it didn't cross (it was tired).

**Multi-Head Splitting** solves this by breaking the model's brain into multiple independent "experts" (called **heads**) that can analyze the sentence from different angles simultaneously.

### 1. The Core Analogy: A Panel of Specialists

Imagine hiring a team of 32 detectives to investigate a crime scene:

- **Detective 1** only looks for chronological order (what happened first, second, third).
    
- **Detective 2** only looks for relationships between people (who knows whom).
    
- **Detective 3** only looks at physical clues and locations.
    

If you only had _one_ detective, they would get overwhelmed trying to notice everything at once. By splitting the work among 32 specialists, you get a complete, multi-layered understanding of the situation instantly.

In an LLM, these specialists are called **Attention Heads**.

### 2. The Math & Logic: Splitting Dimensions

Remember that in modern LLMs, every token is represented by a massive vector containing **4,096 numbers** ($d_{model} = 4,096$).

Instead of forcing all 4,096 numbers to calculate attention together in one giant lump, the model **splits those 4,096 numbers equally across multiple heads** (e.g., $h = 32$ heads).

#### The Mathematical Breakdown:

1. **Head Dimension ($d_k$):** The size of each individual head's slice is calculated by dividing the total hidden dimension by the number of heads:
    
    $$d_k = \frac{d_{model}}{\text{Number of Heads}} = \frac{4096}{32} = 128$$
    
    Each of the 32 heads gets its own private mini-vector of 128 numbers.
    
2. **Tensor Reshaping:**
    
    - Before splitting, our Query tensor has the shape: `[Batch Size, Sequence Length, Hidden Dimension]` $\rightarrow$ `[1, 3, 4096]`.
        
    - After multi-head splitting, the tensor is reshaped and transposed into: `[Batch Size, Number of Heads, Sequence Length, Head Dimension]` $\rightarrow$ `[1, 32, 3, 128]`.
        

This allows the computer to calculate attention for all 32 heads **in parallel** on the GPU, saving massive amounts of time.

### 3. Python Code Implementation (PyTorch)

Here is how code takes a single 4,096-dimensional tensor and splits it cleanly into 32 multi-head slices:

Python

```python
import torch

batch_size = 1
seq_len = 3      # 3 tokens in our sentence
d_model = 4096   # Total hidden dimensions
num_heads = 32   # Number of independent attention heads
head_dim = d_model // num_heads  # 4096 / 32 = 128 dimensions per head

# Simulated Query tensor shape: [1, 3, 4096]
Q = torch.randn(batch_size, seq_len, d_model)

# Step 1: Reshape the hidden dimension into (num_heads, head_dim)
# New shape: [1, 3, 32, 128]
Q_reshaped = Q.view(batch_size, seq_len, num_heads, head_dim)

# Step 2: Transpose dimensions so that 'num_heads' comes second 
# (This groups each head's data together for parallel GPU math)
# Final shape: [1, 32, 3, 128]
Q_multi_head = Q_reshaped.transpose(1, 2)

print(f"Original Q shape:      {Q.shape}")
print(f"Multi-Head Q shape:    {Q_multi_head.shape}")
# Output: [1, 32, 3, 128] -> Ready for 32 heads to calculate attention simultaneously!
```

### Why This Matters for the Pipeline:

Now that the Queries, Keys, and Values have been split into 32 parallel heads, the model is fully prepared for **Step 12: Attention Score Dot-Products**, where each head independently multiplies its Queries and Keys to measure how strongly words relate to each other!