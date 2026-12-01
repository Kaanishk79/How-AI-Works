**Softmax Normalization** is Step 15 in the Transformer pipeline.

  

Right after applying our causal mask in Step 14, we have a grid of scores that include positive numbers, negative numbers, and negative infinities (`-inf`). Before we can use these scores to blend word meanings together, we must convert them into **true percentages (probabilities) that add up to exactly 100% (or 1.0).**

  

This conversion is handled by the **Softmax function**.

  

### 1. The Core Problem: Why We Need Percentages

Think about how attention works. When the model looks at the word `"cat"`, it wants to gather context from all the words that came before it (`"The"`, `"cat"`, `"sat"`).

  

- It doesn't want to add _all_ of their meanings equally.
    
- It wants to give a **high percentage** of attention to relevant words, a **low percentage** to unrelated words, and **zero percent** to future words (which were blocked by `-inf`).
    

Raw attention scores (like `4.2`, `-1.5`, or `8.9`) cannot be used directly as weights because they aren't bounded between 0 and 1, and they don't add up to a clean total. Softmax fixes this.

  

### 2. The Math & Logic of Softmax

The Softmax function performs two operations on every score in a row:

  

#### Step A: Exponentiation ($e^x$)

First, it passes every score through the exponential function ($e^x$, where $e$ is Euler's number, roughly `2.718`).

  

- **Why?**
    
    1. It turns any negative number into a positive number (because $e$ raised to any power is always positive).
        
    2. It stretches out the differences—making big scores dramatically larger and small scores close to zero.
        
    3. **The `-inf` Magic:** If a score was set to negative infinity (`-inf`) by our causal mask, $e^{-\infty}$ equals **0**. The future word is instantly wiped out.
        

#### Step B: Division (Normalization)

Next, it divides each exponentiated score by the **sum of all exponentiated scores** in that row.

  

$$\text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_{j} e^{x_j}}$$

This ensures that every single score in the row is turned into a decimal fraction between `0.0` and `1.0`, and **all the fractions in that row add up to exactly `1.0` (100%)**.

  

### 3. Step-by-Step Numerical Example

Imagine a row of three raw attention scores for a word: `[2.0, 1.0, 0.0]`

  

1. **Apply Exponentiation ($e^x$):**
    
    - $e^{2.0} \approx 7.39$
        
    - $e^{1.0} \approx 2.72$
        
    - $e^{0.0} = 1.00$
        
    - _Sum of all values:_ $7.39 + 2.72 + 1.00 = 11.11$
        
2. **Divide by the Total Sum (Normalize):**
    
    - Score 1: $\frac{7.39}{11.11} = \mathbf{0.665}$ (66.5%)
        
    - Score 2: $\frac{2.72}{11.11} = \mathbf{0.245}$ (24.5%)
        
    - Score 3: $\frac{1.00}{11.11} = \mathbf{0.090}$ (9.0%)
        

**The Result:** Our raw scores are now clean, stable percentages (`66.5%`, `24.5%`, `9.0%`) that always add up to 100%!

  

### 4. Python Code Implementation (PyTorch)

Here is how Softmax is written in PyTorch using `torch.softmax`:

Python

```
import torch

# Simulated masked attention scores shape: [1, 32, 3, 3]
masked_scores = torch.tensor([[[
    [2.0, float('-inf'), float('-inf')],
    [1.0,  3.0,          float('-inf')],
    [0.5,  1.5,          2.5         ]
]]]) # 1 batch, 1 head, 3x3 matrix

# Apply Softmax along the last dimension (dim=-1)
attention_weights = torch.softmax(masked_scores, dim=-1)

print("Attention Weights (Probabilities summing to 1.0 per row):")
print(attention_weights[0, 0])
# Output:
# tensor([[1.0000, 0.0000, 0.0000],  -> Row 1: 100% weight on word 1, 0% on future words
#         [0.1192, 0.8808, 0.0000],  -> Row 2: Distributed between word 1 and 2
#         [0.0900, 0.2447, 0.6652]]) -> Row 3: Distributed across valid history
```
