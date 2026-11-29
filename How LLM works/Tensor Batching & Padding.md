**Tensor Batching & Padding** is Step 8 in the pipeline. Up to this point, we have prepared individual sentences by turning them into embedding vectors and adding positional information.

However, modern AI models do not process sentences one by one. To get the maximum speed out of powerful computer graphics cards (GPUs), we group sentences together into groups called **batches** and organize them into neat mathematical structures called **tensors**.

### 1. The Core Problem: The "Jagged Sentence" Dilemma

Imagine you are processing two sentences to send to an AI:

- Sentence 1: `"Hi"` (2 words/tokens)
    
- Sentence 2: `"The cat sat on the mat"` (6 words/tokens)
    

Computers (and especially GPUs) are designed to process massive rectangular grids of numbers all at once. They struggle with "jagged" data where one row has 2 items and the next has 6. To feed them into the GPU simultaneously, **all sentences in a batch must be forced to have the exact same length.**

### 2. The Solution: Padding

To make all sentences the same length, we use a process called **Padding**:

1. We find the longest sentence in our batch (in this case, 6 tokens).
    
2. For any sentence that is shorter, we fill the remaining empty slots with a special **Padding Token** (often represented as `<pad>`, with an ID of `0`).
    

#### Visual Example:

- **Original Sentence 1:** `[101, 2450]` (Length: 2)
    
- **Padded Sentence 1:** `[101, 2450, 0, 0, 0, 0]` (Padded to length 6)
    
- **Sentence 2:** `[101, 2450, 1820, 315, 262, 4812]` (Length: 6)
    

Now, both sentences have an exact length of 6. They can be stacked neatly on top of each other to form a rectangular 3D box of numbers (a **Tensor**).

### 3. The Math & Tensor Shape

Once padded, the batch forms a 3D tensor with the shape:

$$\text{Tensor Shape} = (\text{Batch Size}, \text{Sequence Length}, \text{Hidden Dimension})$$

- **Batch Size:** How many sentences are being processed at the exact same time (e.g., 2 sentences).
    
- **Sequence Length:** The length of the longest sentence after padding (e.g., 6 tokens).
    
- **Hidden Dimension:** The size of the embedding vector for each token (e.g., 4,096 numbers).
    

So, our final tensor shape for this batch becomes:

$$(2, 6, 4096)$$

### 4. The Sidekick: The Attention Mask

Padding introduces a new problem: _The AI doesn't know that `0` stands for "nothing" (padding)._ If left alone, the model will try to find relationships between real words and the empty padding zeros, which ruins the math.

To fix this, we create an **Attention Mask**—a companion array made of `1`s and `0`s:

- Real tokens get a mask value of `1` (meaning: "Pay attention to this!").
    
- Padding tokens get a mask value of `0` (meaning: "Ignore this completely!").
    

### 5. Python Code Implementation (PyTorch)

Here is how padding and batching are handled in code using PyTorch:

Python

```python
import torch
import torch.nn.functional as F

# Two sentences with different lengths (represented as dummy embedding vectors)
# Sentence 1: length 2, Hidden Dim 4
sent_1 = torch.tensor([[1.5, 2.1, 0.5, 1.1], 
                       [2.2, 1.0, 1.8, 0.4]])

# Sentence 2: length 4, Hidden Dim 4
sent_2 = torch.tensor([[0.1, 0.2, 0.3, 0.4], 
                       [0.5, 0.6, 0.7, 0.8], 
                       [0.9, 1.0, 1.1, 1.2], 
                       [1.3, 1.4, 1.5, 1.6]])

# We want both sentences to match the max length of 4.
# torch.nn.functional.pad adds zeros to the end of Sentence 1.
# Padding format: (dim2_left, dim2_right, dim1_left, dim1_right)
padded_sent_1 = F.pad(sent_1, (0, 0, 0, 2)) # Adds 2 rows of zeros at the bottom

# Now stack them into a single Batch Tensor of shape [2, 4, 4]
batch_tensor = torch.stack([padded_sent_1, sent_2])

print(f"Batch Tensor Shape: {batch_tensor.shape}")
# Output: torch.Size([2, 4, 4]) -> 2 sentences, max length 4, 4 dimensions per token.
```


Now that the data is structured into a clean, uniform batch tensor accompanied by an attention mask, it finally crosses the threshold into **Phase 3: The Transformer Decoder Blocks**, starting with Layer Normalization and Self-Attention!