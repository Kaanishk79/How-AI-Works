**Causal Masking** is Step 14 in the Transformer pipeline.

  

Right after scaling our attention scores in Step 13, the model applies a **causal mask** to the score matrix. This is one of the most important rules in modern generative LLMs because it prevents the AI from **"cheating"** by looking into the future.

  

### 1. The Core Problem: Why LLMs Need to Be Blind to the Future

When an LLM is training or generating text, it processes sentences in a specific direction: left to right.

  

Imagine an AI is trying to predict the next word in this sentence:

  

> _"The cat sat on the..."_
> 
>   

If the model is analyzing the word `"cat"`, it should **only** be allowed to look at words that came _before_ it (`"The"`). It must **not** be allowed to look ahead at the future words (`"sat on the..."`) because if it could see what's coming, it wouldn't be predicting anything—it would just be copying the answers from the end of the sentence!

  

During training, we feed the entire sentence into the computer all at once to make training fast on GPUs. Without a causal mask, word #1 would instantly peek at word #10, ruining the model's ability to learn how to predict text sequentially.

  

### 2. The Logic & Analogy: The Bookmark Rule

Think of causal masking like reading a mystery novel line by line:

  

- You place a physical bookmark or index card over the page so you can only see the sentences you have already read.
    
- Any text further down the page is completely covered up.
    

In an LLM, the causal mask covers up all future word relationships with a mathematical barrier.

  

### 3. The Math: The Negative Infinity Trick

Mathematically, the causal mask is a grid filled with zeros and negative infinities (`-inf`).

  

1. **The Mask Matrix:** A square grid is created where all positions _above_ the diagonal line (representing future words) are filled with `-inf`, and positions on or _below_ the diagonal are filled with `0`.
    
2. **Adding the Mask:** This mask is added directly to our scaled attention score matrix from Step 13:
    
    $$\text{Masked Scores} = \text{Scaled Scores} + \text{Causal Mask}$$
    

#### What happens to `-inf`?

When these scores pass into the next step (**Step 15: Softmax**), any score that was turned into negative infinity becomes **zero percent probability** ($e^{-\infty} = 0$). The model completely ignores future words as if they don't even exist.

  

### 4. Step-by-Step Visual Example

Imagine a 3-word sentence: `"The cat sat"` ($3 \times 3$ matrix).

  

Before Masking (Raw relationship scores between all words):

  

$$\begin{pmatrix} \text{The} \rightarrow \text{The} & \text{The} \rightarrow \text{cat} & \text{The} \rightarrow \text{sat} \\ \text{cat} \rightarrow \text{The} & \text{cat} \rightarrow \text{cat} & \text{cat} \rightarrow \text{sat} \\ \text{sat} \rightarrow \text{The} & \text{sat} \rightarrow \text{cat} & \text{sat} \rightarrow \text{sat} \end{pmatrix}$$

After Causal Masking (Future connections are blocked out with $-\infty$):

  

$$\begin{pmatrix} \text{Score} & -\infty & -\infty \\ \text{Score} & \text{Score} & -\infty \\ \text{Score} & \text{Score} & \text{Score} \end{pmatrix}$$

- Row 1 (`"The"`): Can only see itself.
    
- Row 2 (`"cat"`): Can see `"The"` and itself.
    
- Row 3 (`"sat"`): Can see `"The"`, `"cat"`, and itself.
    

### 5. Python Code Implementation (PyTorch)

Here is how a causal mask is created and applied in PyTorch using `torch.triu` (upper triangle):

Python

```python
import torch

seq_len = 3
# Simulated scaled attention scores shape: [1, 32, 3, 3]
scores = torch.randn(1, 32, seq_len, seq_len)

# 1. Create a causal mask using torch.full where upper triangle above diagonal is -inf
# diagonal=1 ensures the main diagonal and lower triangle remain 0
mask = torch.full((seq_len, seq_len), float('-inf'))
mask = torch.triu(mask, diagonal=1)

print("Causal Mask Matrix:")
print(mask)
# Output:
# tensor([[ 0., -inf, -inf],
#         [ 0.,  0., -inf],
#         [ 0.,  0.,  0.]])

# 2. Add the mask to the attention scores
masked_scores = scores + mask

print("\nMasked Scores (Future slots are now -inf):")
print(masked_scores[0, 0]) # View first head's matrix
```
