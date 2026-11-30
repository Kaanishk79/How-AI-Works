**Second Residual Connection Addition** is Step 23 in the Transformer pipeline.

  

Right after our token vectors pass through the MLP down-projection layer (Step 22), the model performs the exact same trick it did after the attention block: **it takes the original vector that entered the MLP block and adds it directly to the output vector.**

  

### 1. The Core Problem: Preserving Identity Through the MLP

Think about what the MLP block just did: it took a standard vector, expanded it into a massive 16,384-dimensional scratchpad, filtered it with an activation function, and compressed it back down.

  

- That is a lot of heavy mathematical transformation.
    
- Without a bypass highway, the unique identity of the token could easily get warped, distorted, or lost in translation during all those multiplications.
    

Just like the first residual connection protected the attention step, **the second residual connection protects the MLP step.**

  

### 2. The Logic & Analogy: The Backup Copy

Imagine you are editing a photo:

  

- You make a copy of the original image, apply heavy filters and changes on a separate layer, and then blend them back together.
    
- By keeping the original image underneath, you ensure that even if your filters are intense, the core structure of the original photo isn't destroyed.
    

In an LLM, the residual connection guarantees that the data entering the MLP block is never erased. It creates a parallel highway so the original signal flows safely around the block and gets added back at the end.

  

### 3. The Math & Formula

Let $x_{\text{in}}$ be the normalized vector that entered the MLP block (from Step 19), and let $\text{MLP}(x_{\text{in}})$ be the processed output coming out of the down-projection layer (Step 22).

  

The second residual connection adds them together:

  

$$\text{Final Block Output} = x_{\text{in}} + \text{MLP}(x_{\text{in}})$$

- **$x_{\text{in}}$:** The pristine input that bypassed the MLP via the shortcut highway.
    
- **$\text{MLP}(x_{\text{in}})$:** The newly calculated facts and logic updates.
    
- **The Result:** A combined vector that successfully merges its prior state with the fresh insights computed by the MLP.
    

### 4. Python Code Implementation (PyTorch)

Here is how the second residual connection is written in code:

  

Python

```python
import torch

# Simulated vector that entered the MLP block (shape: [1, 3, 4096])
x_in = torch.randn(1, 3, 4096)

# Simulated output coming out of the MLP Down-Projection layer
mlp_output = torch.randn(1, 3, 4096)

# Apply the Second Residual Connection (add x_in to mlp_output)
block_final_output = x_in + mlp_output

print(f"Incoming MLP input shape:  {x_in.shape}")
print(f"MLP down-projection shape: {mlp_output.shape}")
print(f"Final block output shape:  {block_final_output.shape}")
# Output: [1, 3, 4096] -> The data has successfully completed one full Transformer Decoder block!
```

