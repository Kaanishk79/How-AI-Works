**MLP Up-Projection** is Step 20 in the Transformer pipeline.

  

Right after normalizing our token vectors following the attention block, the data enters the **Multi-Layer Perceptron (MLP)**—often called the Feed-Forward Network. The very first thing this block does is an **Up-Projection**, which takes the standard vector size and expands it into a much wider space.

  

### 1. The Core Concept: Expanding the Workspace

To understand why an LLM needs to expand its vectors, think about how humans solve complex problems:

  

- When you are given a tricky math or logic puzzle, you pull out a large blank sheet of scratchpad paper. You write out details, test different angles, and expand your thoughts before summarizing your final answer.
    
- The **Up-Projection** acts as that giant scratchpad.
    

While Self-Attention is busy moving information _between_ different words in a sentence, the MLP block focuses on processing _each individual word independently_, giving it extra breathing room to compute facts, grammar rules, and logical associations.

  

### 2. The Math & Logic

An up-projection layer is a standard neural network linear transformation, but with one key feature: **it increases the number of dimensions.**

  

#### The Formula:

Let $x$ be our incoming normalized token vector of size $d_{model}$ (e.g., 4,096 numbers). The model multiplies $x$ by a massive Up-Projection Weight Matrix ($W_{up}$) that expands the hidden dimension to a much larger intermediate size ($d_{ff}$, typically **4 times larger**, such as $16,384$ numbers):

  

$$\text{Expanded Output} = x \cdot W_{up}$$

- **Input Vector ($x$):** Shape `[Batch, Seq_Len, 4096]`
    
- **Up-Projection Weight Matrix ($W_{up}$):** Shape `[4096, 16384]`
    
- **Expanded Output Shape:** `[Batch, Seq_Len, 16384]`
    

By blowing the vector up from 4,096 numbers to 16,384 numbers, the model creates thousands of new "feature slots" to analyze intricate combinations of data.

  

### 3. Step-by-Step Numerical Example

Imagine our vector size is tiny ($d_{model} = 2$), and our up-projection expands it to size 4 ($d_{ff} = 4$).

  

1. **Incoming Token Vector ($x$):**
    
    $$x = [1.5, -2.0]$$
    
2. **Up-Projection Weight Matrix ($W_{up}$):** A $2 \times 4$ grid of numbers:
    
    $$W_{up} = \begin{pmatrix} 1.0 & 0.5 & -1.0 & 2.0 \\ 0.2 & 1.5 & 0.8 & -0.5 \end{pmatrix}$$
    
3. **Matrix Multiplication ($x \cdot W_{up}$):**
    
    - Slot 1: $(1.5 \times 1.0) + (-2.0 \times 0.2) = 1.5 - 0.4 = \mathbf{1.1}$
        
    - Slot 2: $(1.5 \times 0.5) + (-2.0 \times 1.5) = 0.75 - 3.0 = \mathbf{-2.25}$
        
    - Slot 3: $(1.5 \times -1.0) + (-2.0 \times 0.8) = -1.5 - 1.6 = \mathbf{-3.1}$
        
    - Slot 4: $(1.5 \times 2.0) + (-2.0 \times -0.5) = 3.0 + 1.0 = \mathbf{4.0}$
        

**The Result:** Our 2-dimensional vector has expanded into a 4-dimensional vector: **`[1.1, -2.25, -3.1, 4.0]`**, ready to be filtered by an activation function.

  

### 4. Python Code Implementation (PyTorch)

Here is how up-projection is written in code using PyTorch:

Python

```python
import torch
import torch.nn as nn

d_model = 4096
d_ff = 4096 * 4  # 16384 (Standard 4x expansion in modern LLMs)

# Simulated normalized input vector (shape: [1, 3, 4096])
x = torch.randn(1, 3, d_model)

# Define the Up-Projection Linear Layer (expands 4096 -> 16384)
up_projection = nn.Linear(d_model, d_ff, bias=False)

# Pass through up-projection
expanded_vector = up_projection(x)

print(f"Original input shape:   {x.shape}")
print(f"Expanded vector shape:  {expanded_vector.shape}")
# Output: [1, 3, 16384] -> The vector is now in its expanded scratchpad space!
```

