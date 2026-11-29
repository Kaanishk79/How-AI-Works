---

---

**Special Token Injection** is Step 5 in the preprocessing pipeline. Once text has been converted into a sequence of standard integer token IDs (Step 4), structural markers called **special tokens** are injected into the array before it enters the neural network.

### 1. The Core Problem: Why Special Tokens Exist

Standard token IDs only represent words and subwords. However, an LLM needs structural instructions to operate effectively:

- **Where does the conversation start and end?** (Requires Beginning-Of-Sequence and End-Of-Sequence markers).
    
- **Who is speaking?** (In a chat model, the AI needs to distinguish between the `system` prompt, the `user` input, and the `assistant` response).
    
- **How do we handle different sentence lengths in a batch?** (When processing multiple prompts at once on a GPU, shorter prompts must be filled with empty **Padding** tokens so all arrays match the exact same tensor length).
    

### 2. The Logic & Rules of Injection

Special tokens are assigned dedicated integer IDs at the very end or beginning of the vocabulary range (e.g., ID `1` for `<pad>`, ID `2` for `<eos>`, ID `3` for `<bos>`).

Unlike text tokens, these are **hardcoded metadata markers** governed by the model's chat template configuration (like Jinja templates used in modern open-source models).

#### Common Special Token Types:

1. **BOS (`<|begin_of_text|>` or `<s>`):** Signals the start of an input sequence.
    
2. **EOS (`<|end_of_text|>` or `</s>`):** Signals the model to stop generating text.
    
3. **Chat Role Markers (`<|im_start|>user`, `<|im_end|>`):** Encapsulate dialogue turns so the model understands conversation structure.
    
4. **PAD (`<pad>`):** Fills unused slots in a batch tensor so all parallel sequences have identical lengths.
    

### 3. Python Code Implementation & Concrete Examples

Here is how special tokens and chat wrappers are injected around raw token IDs:

Python

```python
# Standardized special token IDs in our toy vocabulary
SPECIAL_TOKENS = {
    "<bos>": 1,
    "<eos>": 2,
    "<pad>": 0,
    "<im_start>": 1000,
    "<im_end>": 1001
}

def inject_special_tokens(token_ids: list, role: str = "user") -> list:
    """
    Wraps raw token IDs with chat template structures, 
    BOS, and EOS markers.
    """
    # Build a structured chat turn: <im_start>role \n text <im_end>
    wrapped_tokens = (
        [SPECIAL_TOKENS["<bos>"]] +
        [SPECIAL_TOKENS["<im_start>"]] + 
        [role_to_id(role)] + 
        token_ids + 
        [SPECIAL_TOKENS["<im_end>"]] +
        [SPECIAL_TOKENS["<eos>"]]
    )
    return wrapped_tokens

def role_to_id(role: str) -> int:
    # Toy mapping for roles (e.g., 'user' vs 'assistant')
    return 500 if role == "user" else 501

# --- Example Execution ---
# Raw token IDs for the text "Hello world" (from Step 4)
raw_ids = [2342, 1289]

final_injected_sequence = inject_special_tokens(raw_ids, role="user")

print(f"Original Token IDs: {raw_ids}")
print(f"After Special Token Injection: {final_injected_sequence}")
# Output structure: 
# [BOS (1), IM_START (1000), USER_ROLE (500), 2342, 1289, IM_END (1001), EOS (2)]
```

### What Happens Next?

With special tokens injected, your discrete integer array is fully structured. It is now ready to leave Phase 1 (Preprocessing) and enter **Phase 2: Embedding & Positional Setup**, where these integer IDs are converted into dense mathematical vectors.