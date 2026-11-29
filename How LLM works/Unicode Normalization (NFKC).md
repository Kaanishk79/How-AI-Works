---

---

**Unicode Normalization (NFKC)** is the very first step an LLM takes before text touches any tokenization algorithm.

To understand why this step is critical, you first need to understand a flaw in human text entry: **multiple distinct byte sequences can produce the exact same visual character on a screen.**

If an LLM didn't normalize text first, writing `"café"` using a precomposed character (`é`) versus writing it as a base letter (`e`) plus a separate combining accent (`´`) would look identical to you, but would generate completely different integer IDs for the model—shattering its understanding of words.

### 1. The Core Problem: Why Normalization Exists

In Unicode, characters can be represented in different ways:

- **Precomposed Form (NFC):** The letter and its accent are stored as a single unified code point.
    
    - Example: `é` = Unicode code point `U+00E9`
        
- **Decomposed Form (NFD):** The letter and the accent are stored as two separate code points.
    
    - Example: `e` (`U+0065`) + combining acute accent (`U+0301`)
        
- **Compatibility Characters (KC):** Special typography variants like full-width letters, circled letters, fractions, or ligatures.
    
    - Example: Full-width capital `Ａ` (`U+FF21`) vs. standard ASCII `A` (`U+0041`).
        
    - Example: Ligature `ﬃ` (`U+FB03`) vs. separate letters `f`, `f`, `i`.
        

Without normalization, your vocabulary would waste thousands of tokens storing duplicate variations of the same letters, and models would fail to recognize words spelled with alternate Unicode encodings.

### 2. The NFKC Algorithm & Logic

**NFKC** stands for **Normalization Form Compatibility Composition**. It is a standardized algorithm defined by the Unicode Consortium (Unicode Standard Annex #15).

The algorithm executes two sequential operations using the official **Unicode Character Database (UCD)** lookup tables:

1. **Compatibility Decomposition (KD):** The algorithm scans the string character by character. If it encounters a "compatibility character" (like a circled number `①`, a superscript `²`, a ligature `ﬃ`, or a full-width letter), it breaks it down into its simpler, fundamental constituent components based on Unicode mapping tables.
    
    - _Example:_ Superscript `²` (`U+00B2`) $\rightarrow$ Digit `2` (`U+0032`).
        
    - _Example:_ Ligature `ﬃ` (`U+FB03`) $\rightarrow$ `f`, `f`, `i`.
        
2. **Canonical Composition (C):** After breaking compatibility characters apart, the algorithm attempts to reassemble characters into their shortest, most standard precomposed forms wherever possible, sorting any remaining combining marks strictly by their **Canonical Combining Class (CCC)** numbers to ensure a deterministic order.
    

### 3. Python Code Implementation & Concrete Examples

In production LLMs (like Hugging Face tokenizers or Llama tokenizers), Python's built-in `unicodedata` library is used to perform this instantly.

Python

```python
import unicodedata

def normalize_text(text: str) -> str:
    """
    Applies NFKC (Normalization Form Compatibility Composition) 
    to standardize Unicode characters.
    """
    return unicodedata.normalize('NFKC', text)

# --- EXAMPLE 1: Compatibility Characters (Full-width & Superscripts) ---
# Notice the full-width 'H', 'e', 'l', 'l', 'o' and superscript '2'
raw_input_1 = "Ｈｅｌｌｏ 🌍²"
normalized_1 = normalize_text(raw_input_1)

print(f"Original:   {raw_input_1}")
print(f"Normalized: {normalized_1}")
# Output: Hello 🌍2 
# (Full-width characters converted to standard ASCII, superscript 2 converted to normal 2)


# --- EXAMPLE 2: Ligatures ---
# The typographic ligature 'ﬃ' (U+FB03)
raw_input_2 = "office ﬃ"
normalized_2 = normalize_text(raw_input_2)

print(f"Original:   {raw_input_2} (Codepoints: {[hex(ord(c)) for c in raw_input_2]})")
print(f"Normalized: {normalized_2} (Codepoints: {[hex(ord(c)) for c in normalized_2]})")
# Output expands the single ligature code point into standard separate letters: f, f, i.
```

### Why LLMs Specifically Need NFKC:

By running NFKC as step 1, the model guarantees that a user typing from an unusual keyboard layout, pasting text from a formatted PDF containing ligatures, or using full-width characters will always feed the exact same clean stream of base characters into **Step 2 (Byte Fallback Conversion)**.