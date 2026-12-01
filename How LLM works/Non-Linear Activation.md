**Non-Linear Activation Functions (SwiGLU / GeLU)** represent Step 21 in the Transformer pipeline.

  

Right after expanding our token vectors into a massive scratchpad space (Step 20, MLP Up-Projection), the data passes through a **non-linear activation function** before it can be compressed back down.

  

### 1. The Core Problem: The "Straight-Line" Trap

To understand why activation functions are mandatory, you have to understand a fundamental limitation of basic mathematics in neural networks.

  

- Every time you multiply a vector by a weight matrix ($x \cdot W$), you are performing a **linear** operation. A linear operation is essentially drawing straight lines.
    
- If you stack ten linear layers on top of each other without anything in between, the entire stack collapses mathematically into **just one single linear layer**. No matter how many layers you add, a straight line cannot bend to capture complex human language, sarcasm, logic, or nuance.
    

**Activation functions introduce "non-linearity"—they bend, curve, and twist the data**, allowing the network to learn complex patterns and make decisions.

  

### 2. GeLU (Gaussian Error Linear Unit)

**GeLU** is an activation function used in many classic Transformer models (like BERT and GPT-2).

  

#### The Logic & Formula:

Older neural networks used a function called ReLU, which completely erased all negative numbers by turning them into zero. GeLU takes a smoother approach. It weights incoming numbers based on how large they are:

  

- Large positive numbers pass right through almost untouched.
    
- Zero and small negative numbers are dampened down.
    
- Extreme negative numbers are pushed close to (but not abruptly cut off at) zero.
    

Mathematically, GeLU multiplies the input $x$ by the probability that a value from a standard normal bell-curve distribution is less than $x$:

  

$$\text{GeLU}(x) = x \cdot P(X \leq x) \approx 0.5x \left(1 + \text{tanh}\left(\sqrt{\frac{2}{\pi}} \left(x + 0.044715 x^3\right)\right)\right)$$

### 3. Modern SwiGLU (Swish Gated Linear Unit)

While GeLU is powerful, modern LLMs (like Llama 3, Mistral, and Gemma) use a more advanced activation function called **SwiGLU**. SwiGLU consistently outperforms older functions by using a **gating mechanism**.

  

#### The Logic of Gating:

Imagine a sliding gate or a valve on a water pipe. The gate looks at the data and decides: _"This information is useful, let it pass through at 100%,"_ while saying for other data: _"This information is useless noise, close the gate and block it."_

  

#### The Math:

SwiGLU splits the expanded vector (from Step 20) into two equal halves.

  

1. It passes the first half through a **Swish function** (which multiplies the input by a sigmoid curve, denoted as $\sigma$):
    
    $$\text{Swish}(x) = x \cdot \sigma(x)$$
    
2. It multiplies that result **element-wise** by the second half (acting as the gate):
    
    $$\text{SwiGLU}(x, y) = \text{Swish}(x) \odot y$$
    

This allows the model to dynamically filter out irrelevant noise while amplifying important features across thousands of dimensions.

  

### 4. Python Code Implementation (PyTorch)

Here is how a modern SwiGLU activation block is written in code:

Python

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # In SwiGLU, we often project into two separate matrices for the gate and the data
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    forward(self, x):
        # 1. Swish activation applied to the gate projection
        gate = F.silu(self.w_gate(x)) # SiLU is mathematically identical to Swish
        
        # 2. Multiply (gate) by the up-projection (the data)
        x_filtered = gate * self.w_up(x)
        
        # 3. Down-project back to model dimension (Step 22)
        output = self.w_down(x_filtered)
        return output

# Test the shape flow
d_model = 4096
d_ff = 16384
x = torch.randn(1, 3, d_model)
swiglu_layer = SwiGLU(d_model, d_ff)
print(f"Input shape: {x.shape}")
```

