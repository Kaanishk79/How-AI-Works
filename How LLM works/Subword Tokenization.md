---

---

**Subword Tokenization (Byte-Pair Encoding - BPE)** is Step 3 in the LLM pipeline. It takes the raw UTF-8 byte stream (or characters) and groups them into efficient subword units.

To understand why this is necessary, you first need to understand the **Vocabulary Dilemma** that early AI models faced.

### 1. The Core Problem: Word-Level vs. Character-Level

Before subword tokenization, engineers faced two bad choices:

1. **Word-Level Tokenization:** Every unique word gets its own ID (e.g., `"apple"` = ID 1200, `"apples"` = ID 1201).
    
    - _The Problem:_ The vocabulary size explodes into millions of words, and if the model sees a typo or a conjugated verb it hasn't seen before, it fails.
        
2. **Character-Level Tokenization:** Every single letter gets an ID (`a` = 1, `b` = 2).
    
    - _The Problem:_ The vocabulary is tiny (256 bytes), but sequences become excessively long. A 500-word essay turns into thousands of tokens, blowing up GPU memory and making it impossible for the model to remember long-range context.
        

**Subword Tokenization** is the statistical sweet spot. It keeps common words as single tokens (`"apple"`), breaks rare or complex words into smaller chunks (`"un-"`, `"-break-"`, `"-able"`), and falls back to individual bytes for unknown symbols.

### 2. The BPE Algorithm & Mathematical Logic

**Byte-Pair Encoding (BPE)** is a data compression algorithm adapted for LLMs. It starts with a base vocabulary of individual characters or bytes and iteratively merges the most frequent pairs based on a massive training text corpus.

#### The Mathematical Formulation:

1. **Corpus Representation:** Let a corpus $C$ be a collection of words, where each word is split into a sequence of symbols (characters/bytes) followed by an end-of-word marker (e.g., `</w>`):
    
    $$\text{"low"} \rightarrow [l, o, w, \text{</w>}]$$
    
2. **Frequency Counting:** The algorithm counts the frequency of every adjacent pair of symbols across the entire corpus:
    
    $$\text{Score}(s_i, s_{i+1}) = \sum \text{Frequency of symbol pair } (s_i, s_{i+1}) \text{ in } C$$
    
3. **Iterative Merging:** It finds the pair with the highest frequency score, merges them into a brand-new single symbol, and adds that new symbol to the vocabulary:
    
    $$\text{New Symbol } S_{new} = (s_i + s_{i+1})$$
    
4. This loop repeats thousands of times until the vocabulary reaches its pre-determined target size ($V$, e.g., $32,000$ to $128,000$ tokens).
    

### 3. Python Code Logic (BPE Merge Simulation)

Here is how a simplified BPE algorithm counts pairs, finds the most frequent pair, and merges them:

Python

```python
def get_vocab_counts(corpus):
    """Counts the frequency of each word/token sequence in the corpus."""
    vocab = {}
    for word in corpus:
        # Represent word as a tuple of characters with an end-of-word marker
        tuple_word = tuple(word) + ('</w>',)
        vocab[tuple_word] = vocab.get(tuple_word, 0) + 1
    return vocab

def get_pair_statistics(vocab):
    """Counts frequencies of all adjacent pairs across the vocabulary."""
    pairs = {}
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i+1])
            pairs[pair] = pairs.get(pair, 0) + freq
    return pairs

def merge_vocab(pair, vocab):
    """Merges the most frequent pair in all words within the vocabulary."""
    bigram = ''.join(pair)
    new_vocab = {}
    for word, freq in vocab.items():
        new_word = []
        i = 0
        while i < len(word):
            # If we find the target pair, merge them into a single string
            if i < len(word) - 1 and (word[i], word[i+1]) == pair:
                new_word.append(pair[0] + pair[1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_vocab[tuple(new_word)] = freq
    return new_vocab

# --- Example Execution ---
# Small training corpus of words with their frequencies
corpus = ["low"] * 5 + ["lowest"] * 2 + ["newer"] * 6 + ["wider"] * 3
vocab = get_vocab_counts(corpus)

# Find the most frequent adjacent pair
pairs = get_pair_statistics(vocab)
best_pair = max(pairs, key=pairs.get)

print(f"Most frequent pair to merge: {best_pair} (Count: {pairs[best_pair]})")
# Output will find the most common adjacent letters in the training words (e.g., ('e', 'r'))
```

### Why LLMs Rely on This:

Once BPE builds a learned "merge table" from terabytes of text, any new input text is processed by applying those exact merge rules in order. Frequent English words remain intact (saving tokens), while rare words are gracefully broken down into familiar subword prefixes and suffixes.