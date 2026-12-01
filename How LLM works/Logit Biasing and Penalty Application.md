**Logit Biasing and Penalty Application** is Step 27 in the Transformer pipeline.

  

Right after generating raw logit scores (Step 26), but before converting them into percentages, the system applies **penalties and biases**. This step acts as a controller or filter that lets engineers tweak the model's behavior—preventing it from repeating words endlessly or forcing it to favor certain topics.

  

### 1. The Core Concept: Tweaking the Audition Scores

Imagine our movie director is watching the auditions (logits).

  

- If an actor has already been cast for three scenes in a row, the director might subtract points from their score so they don't dominate the entire movie (**Repetition Penalty**).
    
- Alternatively, if the director really wants a specific guest star to appear, they can instantly add bonus points to that actor's score (**Logit Bias**).
    

In an LLM, penalties and biases modify the raw logit scores directly before the final choice is made.

  

### 2. Repetition Penalty (The Anti-Echo Guard)

Without a repetition penalty, LLMs can sometimes get stuck in loops, repeating the same phrase over and over (e.g., _"The cat sat on the mat, on the mat, on the mat..."_).

  

#### The Logic & Math:

The system keeps track of every token that has _already_ been generated in the current response. If the model considers outputting one of those previously used words again, its logit score is divided or multiplied by a penalty factor ($\alpha$).

  

- If a logit is **positive**, it is divided by the penalty (shrinking its score):
    
    $$\text{Penalized Logit} = \frac{\text{Logit}}{\alpha} \quad (\text{where } \alpha > 1.0)$$
    
- If a logit is **negative**, it is multiplied by the penalty (making it even lower and less likely to be chosen):
    
    $$\text{Penalized Logit} = \text{Logit} \times \alpha$$
    

By shrinking the scores of words that were just used, the model is forced to pick fresh, alternative vocabulary.

  

### 3. Logit Bias (Manual Tuning)

**Logit Bias** allows you to hardcode rules into the generation process by manually adding or subtracting a fixed number to specific token IDs.

  

- **Positive Bias:** Adding `+5.0` to the token ID for `"apple"` ensures the model will almost certainly choose that word.
    
- **Negative Bias (Banning):** Setting a token's logit to `-inf` completely bans that word from ever appearing in the response.
    

### 4. Step-by-Step Numerical Example

Suppose our raw logit scores for four words are:

  

$$\text{Logits} = [\text{"cat"}: 4.0, \, \text{"dog"}: 5.0, \, \text{"the"}: 6.0, \, \text{"running"}: 2.0]$$

Suppose the word **`"the"`** was already used in the previous sentence, so we apply a **Repetition Penalty** of `1.5`:

  

- Logit for `"the"`: $\frac{6.0}{1.5} = \mathbf{4.0}$
    

Now suppose we applied a **Logit Bias** of `+3.0` to boost the word **`"running"`**:

  

- Logit for `"running"`: $2.0 + 3.0 = \mathbf{5.0}$
    

**The New Adjusted Logits:**

  

$$\text{Adjusted Logits} = [\text{"cat"}: 4.0, \, \text{"dog"}: 5.0, \, \text{"the"}: 4.0, \, \text{"running"}: 5.0]$$

The repetition penalty successfully knocked `"the"` down, giving other words a fair chance!

  

### 5. Python Code Implementation

Here is how repetition penalties and biases are applied in code:

Python

```python
import torch

# Simulated raw logits for 4 vocabulary items: ["cat", "dog", "the", "running"]
logits = torch.tensor([4.0, 5.0, 6.0, 2.0])

# Track which token IDs were previously used in the text
previously_used_token_ids = [2] # Index 2 corresponds to "the"

# 1. Apply Repetition Penalty (e.g., penalty factor of 1.5)
penalty_factor = 1.5
for idx in previously_used_token_ids:
    if logits[idx] > 0:
        logits[idx] = logits[idx] / penalty_factor
    else:
        logits[idx] = logits[idx] * penalty_factor

# 2. Apply Logit Bias (e.g., add +3.0 bias to "running", which is index 3)
logits[3] += 3.0

print(f"Adjusted Logits after Penalties & Bias: {logits}")
# Output: tensor([4.0000, 5.0000, 4.0000, 5.0000])
```

