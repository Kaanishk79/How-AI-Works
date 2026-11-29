---

---

**Token ID Mapping** is Step 4 in the LLM preprocessing pipeline. Once text has been split into subwords via BPE (Step 3), those subword strings must be translated into **integer IDs** so that mathematical operations can be performed on them.

### 1. The Core Logic: The Tokenizer Vocabulary Dictionary

An LLM's tokenizer is built around a static **Vocabulary Dictionary** ($V$), which maps every known subword, character, or byte to a unique integer index (ranging from $0$ to $V_{max}-1$, where $V_{max}$ is typically $32,000$ to $128,000$).

#### The Mapping Function:

Let $T = [s_1, s_2, s_3, \dots, s_n]$ be the sequence of subword tokens produced by the BPE algorithm. The mapping function $f: S \rightarrow \mathbb{N}$ looks up each subword $s_i$ in the vocabulary dictionary:

$$\text{Token ID}_i = \text{VocabDict}[s_i]$$

If a subword is not found in the dictionary, the tokenizer triggers its fallback mechanism (such as mapping to raw byte IDs or a designated `<UNK>` token).

### 2. Python Code Implementation & Concrete Examples

Here is how a tokenizer vocabulary lookup works under the hood:

Python

```python
# A simplified toy vocabulary dictionary mapping subwords to unique integer IDs
vocab_dictionary = {
    "The": 101,
    " cat": 2450,
    " sat": 1820,
    " on": 315,
    " the": 262,
    " mat": 4812,
    "</w>": 2
}

def map_tokens_to_ids(tokens: list, vocab: dict) -> list:
    """
    Translates a list of subword strings into their corresponding integer IDs.
    """
    token_ids = []
    for token in tokens:
        # Look up token in dictionary; if missing, assign an unk ID (e.g., 0)
        token_id = vocab.get(token, 0)
        token_ids.append(token_id)
    return token_ids

# --- Example Execution ---
# Suppose BPE tokenized the sentence "The cat sat on the mat" into these subwords:
bpe_tokens = ["The", " cat", " sat", " on", " the", " mat"]

ids = map_tokens_to_ids(bpe_tokens, vocab_dictionary)

print(f"Subword Tokens: {bpe_tokens}")
print(f"Mapped Integer IDs: {ids}")
# Output: [101, 2450, 1820, 315, 262, 4812]
```

### Why This Is the Bridge to Mathematics:

At this exact point, human text ceases to exist inside the computer's pipeline. The text is now strictly an array of integers (e.g., `[101, 2450, 1820, ...]`).

These integers are not yet ready to enter a neural network directly (because math operations like multiplication don't make sense on arbitrary IDs like "cat = 2450"), which brings us right into **Step 5: Special Token Injection** and subsequently **Phase 2: Embedding Lookups**.