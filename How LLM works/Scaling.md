**Scaling** is Step 13 in the Transformer pipeline.

Right after multiplying our Queries ($\mathbf{Q}$) by our Keys ($\mathbf{K}^T$) in Step 12, we get a grid of raw relationship scores. Before we can use those scores to measure attention, we have to run them through a scaling formula.

### 1. The Core Problem: The "Exploding Numbers" Trap

To understand why scaling is necessary, you have to look at what happens when you multiply massive lists of numbers together.

In modern LLMs, each attention head's vector size ($d_k$) is typically **128 dimensions**. When you take the dot-product of two vectors containing 128 numbers, you are adding up 128 multiplications.

- As the vector size ($d_k$) gets larger, the resulting dot-product numbers grow wildly large—ranging from negative hundreds to positive hundreds.
    

#### Why huge numbers break the AI:

In the very next step (**Step 15: Softmax**), these scores are turned into percentage probabilities that sum up to 100%.

- If you feed massive, extreme numbers into a Softmax function, it becomes "overconfident." It will give a single word a probability of `99.9999%` and give every other word `0.0000%`.
    
- When this happens, the **gradients** (the error signals the model uses to learn during training) shrink to absolute zero. The model stops learning entirely—a disaster known in AI engineering as the **vanishing gradient problem**.
    

### 2. The Mathematical Formula

To prevent numbers from growing out of control, we **scale down** the raw attention scores by dividing them by the square root of the head dimension ($\sqrt{d_k}$).

$$\text{Scaled Scores} = \frac{Q \cdot K^T}{\sqrt{d_k}}$$

- **$Q \cdot K^T$:** The raw dot-product attention scores from Step 12.
    
- **$d_k$:** The dimension size of a single attention head (e.g., $128$).
    
- **$\sqrt{d_k}$:** The square root of that dimension (e.g., $\sqrt{128} \approx 11.31$).
    

### 3. Step-by-Step Numerical Example

Imagine your attention head dimension is $d_k = 4$, so its square root is $\sqrt{4} = 2$.

1. Suppose the dot-product between two word vectors produces a massive raw score: **`16.0`**.
    
2. If we feed `16.0` straight into the probability function, it creates extreme mathematical imbalance.
    
3. We divide that score by $\sqrt{d_k}$ ($2$):
    
    $$\text{Scaled Score} = \frac{16.0}{2} = 8.0$$
    
4. **`8.0`** is a much healthier, stable number. It retains the relative relationship between the words without blowing up the probability calculations that follow.
    

### 4. Python Code Implementation (PyTorch)

Here is how scaling is written in code right after calculating the dot-product scores:

Python

```python
import torch
import math

batch_size = 1
num_heads = 32
seq_len = 3
head_dim = 128  # d_k

# Simulated raw attention scores (Q * K^T) shape: [1, 32, 3, 3]
raw_scores = torch.randn(batch_size, num_heads, seq_len, seq_len) * 20.0 # Unscaled large numbers

# 1. Calculate the scaling factor: square root of head_dim (sqrt(128))
scaling_factor = math.sqrt(head_dim)

# 2. Divide raw scores by the scaling factor
scaled_scores = raw_scores / scaling_factor

print(f"Max raw score before scaling: {raw_scores.max().item():.2f}")
print(f"Max scaled score after scaling: {scaled_scores.max().item():.2f}")
# Output: The numbers are safely shrunken down to a stable range!
```

### What Happens Next?

Now that our scores are safely scaled, they encounter **Step 14: Causal Masking** (setting future words to negative infinity so the model cannot "cheat" and look ahead at text it hasn't generated yet) before passing into Softmax!