# Anatomy of an LLM: The Complete Processing Pipeline
#llm #ai  #architecture #machine-learning

---
## Phase 1: Input Preprocessing & Tokenization
- **[[Unicode Normalization (NFKC)]]**: Raw text characters are normalized into a standardized byte format so characters with different visual representations (e.g., accented letters) are handled uniformly.
- **[[Byte Fallback Conversion]]:** Characters are broken down into raw UTF-8 bytes (numbers 0–255) to guarantee no unknown character errors occur.

- **[[Subword Tokenization | Subword Tokenization (BPE / SentencePiece)]]**: The tokenizer scans the byte stream and iteratively merges frequent byte/character pairs based on a pre-trained vocabulary merge list.

- **[[Token ID Mapping]]:** Subword strings are translated into integer IDs by looking them up in the model's vocabulary dictionary.

- **[[Special Token Injection]]:** Structural formatting tokens (such as `<|im_start|>`, `<|im_end|>`, system prompts, or turn markers) are prepended, appended, or inserted to structure the conversation for the model.
---
## Phase 2: Embedding & Positional Setup

- **[[Token Embedding Lookup]]:** Each integer token ID is used to index into the static Embedding Matrix ($E$), retrieving a dense multi-dimensional vector ($d_{model}$) for each token.
    
- **[[Positional Encoding | Positional Encoding / RoPE Application]]:** Positional information is injected either by adding sine/cosine positional vectors or applying **Rotary Position Embeddings (RoPE)** directly to the vector representations so the model tracks token order.
    
- **[[Tensor Batching & Padding]]:** Input tensors are shaped into standard dimensions `(batch_size, sequence_length, hidden_dimension)` ready for parallel GPU matrix multiplication.
---
## Phase 3: The Transformer Decoder Block Loop (Repeated $N$ Times, e.g., 32 to 80 times)

Inside each Transformer layer, data passes through two major sub-layers (Attention and MLP), bookended by normalization and residual connections:

- **[[Pre-Attention Layer Normalization | Pre-Attention Layer Normalization (RMSNorm / LayerNorm)]]:** Vector values are normalized to stabilize training and inference gradients before entering attention.
    
- **[[Linear Projections]] ($\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$) :** The hidden states are multiplied by weight matrices to create **Queries ($\mathbf{Q}$)**, **Keys ($\mathbf{K}$)**, and **Values ($\mathbf{V}$)**.

- **[[Multi-Head Splitting]]:** The $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ tensors are split across multiple "attention heads" so the model can look at different linguistic relationships simultaneously.
    
- **[[Attention Score Dot-Product]]:** The Query and Key matrices are multiplied ($\mathbf{Q} \mathbf{K}^T$) to calculate how much relevance every token has to every other token.
    
-  **[[Scaling]]:** The dot-product scores are divided by the square root of the head dimension ($\sqrt{d_k}$) to prevent exploding gradients.
    
-  **[[Causal Masking]]:** Future tokens are masked out (set to negative infinity) so the model cannot "cheat" and look ahead at words it hasn't generated yet.
    
-  **[[Softmax Normalization]]:** Raw attention scores are passed through a Softmax function, turning them into percentage weights that sum to 1.0.
    
-  **[[Context Vector Calculation]]:** The attention weights are multiplied by the Value matrix ($\mathbf{V}$) to produce a context-rich vector.
    
-  **[[Head Concatenation & Output Projection]] ($W_o$):** All attention head outputs are stitched back together and multiplied by an output weight matrix.
    
-  **[[First Residual Connection Addition]]:** The original input tensor entering this block is _added_ back to the attention output (skip connection) to prevent signal degradation.
    
-  **[[Pre-MLP Layer Normalization]]:** Normalization is applied again before the feed-forward network.
    
-  **[[MLP Up-Projection]]:** Vectors pass through a linear layer expanding the hidden dimension.
    
-  **[[Non-Linear Activation]] (SwiGLU / GeLU):** An activation function filters the data, turning off inactive neurons and letting important signals pass.
    
-  **[[MLP Down-Projection]]:** The expanded data is projected back down to the model's standard hidden dimension size.
    
-  **[[Second Residual Connection Addition]]:** The input to the MLP sub-layer is added back to its output.
---
## Phase 4: Output Generation & Sampling

-  **[[Final Layer Normalization]]:** The final hidden state vector of the very last token in the sequence is normalized.
    
-  **[[Language Model Head Projection]]:** The vector is multiplied by the model's output weight matrix (often tied to the embedding matrix) to project it back onto the entire vocabulary space.
    
-  **[[Logit Generation]]:** Raw, unconstrained numerical scores (**logits**) are produced for every single token in the vocabulary (e.g., 32,000 to 128,000 scores).
    
-  **[[Logit Biasing / Penalty Application]]:** Repetition penalties, frequency penalties, or presence penalties are applied directly to the logits to discourage looping or boring text.
    
-  **Temperature Scaling:** All logits are divided by a temperature value ($T$) to flatten or sharpen the distribution.
    
-  **Softmax Probability Conversion:** Logits are converted into true probability percentages summing to 100%.
    
-  **Token Selection / Sampling Strategy:**
    
    - _Greedy Search:_ Picks the single highest probability token.
        
    - _Top-K / Top-P (Nucleus) Sampling:_ Filters out low-probability tail tokens and randomly samples from the remaining viable pool based on probability weights.
        
-  **ID to Text Decoding:** The selected integer token ID is translated back into its string/byte counterpart.
---
## Phase 5: The Autoregressive Loop

-  **Context Window Appending:** The newly generated token is appended to the end of the original input sequence.
    
-  **Termination Check:** The system checks if the generated token is an `<EOS>` (End of Sequence) token or if the maximum token length limit has been reached.
    
    - _If yes:_ The generation stops and the full text is outputted to the user.
        
    - _If no:_ The entire expanded sequence loops back to **Step 8** to generate the next single token.