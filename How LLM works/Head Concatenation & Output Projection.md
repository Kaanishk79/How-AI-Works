**Head Concatenation & Output Projection** is Step 17 in the Transformer pipeline.

  

Up to this point, our model has split its brain into **32 independent attention heads**, with each head working on its own private slice of data (a tiny vector of size 128). Now that each head has finished calculating its own context vectors, we need to bring all those separate pieces back together into one unified message.

  

### Part 1: Head Concatenation (Stitching the Slices Back Together)

#### 1. The Core Problem

Remember that our model's main language pipeline expects every token to be represented by a massive vector of **4,096 numbers** ($d_{model}$). But right now, our data is trapped inside 32 separate boxes of 128 numbers each (`[1, 32, 3, 128]`).

  

If we want the rest of the neural network to read this data, we have to glue all those 128-number slices back into one long 4,096-number line.

  

#### 2. The Logic & Shape Change

**Concatenation** simply means taking separate arrays and laying them end-to-end in a straight line.

  

- **Before Concatenation:** 32 separate head slices of size 128. Shape: `[Batch, Heads, Seq_Len, Head_Dim]` $\rightarrow$ `[1, 32, 3, 128]`
    
- **After Concatenation:** All slices glued together into one big vector of size 4,096. Shape: `[Batch, Seq_Len, Hidden_Dim]` $\rightarrow$ `[1, 3, 4096]`
    

### Part 2: Output Projection ($W_o$)

Just gluing the heads together isn't quite enough. While the heads were working independently, they couldn't talk to each other. Head #1 didn't know what Head #2 discovered.

  

To fix this, we pass the newly concatenated vector through a final **Output Weight Matrix**, denoted as $\mathbf{W_o}$ (also called the O-projection).

  

#### 1. The Math & Logic

The concatenated vector is multiplied by a massive trainable weight matrix $\mathbf{W_o}$ of size $d_{model} \times d_{model}$ (e.g., $4096 \times 4096$).

  

$$\text{Attention Output} = \text{Concatenated Vector} \cdot W_o$$

- **What $W_o$ does:** It acts like a master editor. It mixes all the insights from the 32 different heads together, allowing them to share information and decide which head's findings are most important for the final output.
    

### 3. Step-by-Step Visual Example

Imagine two heads each producing a 2-dimensional vector for a word:

  

- **Head 1 Output:** `[1.0, 2.0]`
    
- **Head 2 Output:** `[3.0, 4.0]`
    

1. **Concatenation:** Glue them end-to-end into a 4-dimensional vector:
    
    $$\text{Concatenated} = [1.0, 2.0, 3.0, 4.0]$$
    
2. **Output Projection ($W_o$):** Multiply this combined vector by the output weight matrix to blend and synthesize the final 4-dimensional representation.
    

### 4. Python Code Implementation (PyTorch)

Here is how concatenation and output projection are written in code:

Python

```python
import torch
import torch.nn as nn

batch_size = 1
seq_len = 3
num_heads = 32
head_dim = 128
d_model = num_heads * head_dim  # 4096

# Simulated multi-head context vectors shape: [1, 32, 3, 128]
context_vectors = torch.randn(batch_size, num_heads, seq_len, head_dim)

# --- STEP 1: HEAD CONCATENATION ---
# Transpose back so heads and head_dim are adjacent, then reshape (flatten)
# Shape changes from [1, 32, 3, 128] -> [1, 3, 32, 128] -> [1, 3, 4096]
concatenated = context_vectors.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

# --- STEP 2: OUTPUT PROJECTION ---
# Define the output weight matrix W_o (linear layer)
W_o = nn.Linear(d_model, d_model, bias=False)

# Project the concatenated vector
final_attention_output = W_o(concatenated)

print(f"Context vectors shape before concat: {context_vectors.shape}")
print(f"Concatenated shape:                  {concatenated.shape}")
print(f"Final Output Projection shape:       {final_attention_output.shape}")
# Output: [1, 3, 4096] -> The multi-head journey is complete, unified, and projected!
```

