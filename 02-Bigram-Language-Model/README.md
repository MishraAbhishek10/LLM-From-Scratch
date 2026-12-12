# Bigram Language Models

This project explores character-level language modeling through two different approaches:

1. Statistical Bigram Language Model
2. Neural Bigram Language Model

Both models learn character-to-character relationships from a dataset of names and generate new names based on learned transition patterns.

The purpose is to understand how language models work, starting with simple frequency-based statistical methods and progressing towards neural network-based learning.

## Dataset

Both models use the [Names Dataset](https://github.com/karpathy/makemore/blob/master/names.txt) from Andrej Karpathy's Makemore project.

- Total names: 32,033
- Vocabulary: 27 characters
- Characters: `a-z` and a special token `.`
- Special token `.` represents both the beginning and the end of a name.

Example:

```text
emma
olivia
ava
isabella
```

## 1. Statistical Bigram Model

**Implementation:** `Statistical_Bigram_Model.ipynb`

### Overview

A Statistical Bigram Model predicts the next character based only on the immediately preceding character.

It learns character transition probabilities by counting how frequently one character follows another in the training dataset.

The conditional probability is:

\[
P(B|A)=\frac{\text{Count}(A,B)}{\text{Count}(A)}
\]

For example, given the name `emma`, the model extracts:

```text
. → e
e → m
m → m
m → a
a → .
```

### Implementation Details

**1. Dataset Preparation**

- Downloaded and loaded the names dataset.
- Inspected the number of names and character statistics.

**2. Character Vocabulary**

Created a vocabulary of 27 characters.

Two dictionaries were used:

- `stoi`: Character to integer mapping.
- `itos`: Integer to character mapping.

**3. Bigram Count Matrix**

Created a 27 × 27 matrix using NumPy.

- Rows represent the current character.
- Columns represent the next character.
- Each entry stores the frequency of a particular character transition.

**4. Probability Matrix**

Converted the frequency matrix into conditional probabilities by normalizing each row.

**5. Visualization**

Visualized the bigram count matrix using Matplotlib to understand character transition frequencies.

**6. Name Generation**

Generated new names using probability-based random sampling with `np.random.choice()`.

**7. Model Evaluation**

Implemented Negative Log-Likelihood and Perplexity to evaluate the model.

### Results

| Metric | Value |
|---|---:|
| Dataset size | 32,033 names |
| Vocabulary size | 27 |
| Matrix dimensions | 27 × 27 |
| Total bigram transitions | 228,146 |
| Average NLL | 2.4540 |
| Perplexity | 11.635 |

### Key Learnings

- How character-level language modeling works.
- How to construct a vocabulary and encode characters.
- How to calculate conditional probabilities.
- How probability distributions can generate new sequences.
- Why a model with a context length of one character has limited predictive capability.
- How NLL and perplexity measure language-model performance.

---

## 2. Neural Bigram Model

**Implementation:** `Neural_Bigram_Model.ipynb`

### Overview

The Neural Bigram Model learns character transition probabilities using a neural network instead of directly calculating them through frequency counting.

The model receives a character as input and predicts the probability distribution of the next character.

Unlike the statistical approach, the neural model learns its weights through backpropagation and gradient descent.

### Architecture

```text
Input Character ID
       |
       v
One-Hot Encoding (27)
       |
       v
Linear Layer (27 × 27)
       |
       v
Logits (27)
       |
       v
Softmax
       |
       v
Next Character Probabilities
```

### Implementation Details

**1. Dataset Preparation**

- Loaded the same names dataset.
- Created input-target character pairs.
- Added the special start/end token `.`.

For example, the name `emma` produces:

| Input | Target |
|---|---|
| `.` | `e` |
| `e` | `m` |
| `m` | `m` |
| `m` | `a` |
| `a` | `.` |

**2. One-Hot Encoding**

Converted character IDs into one-hot vectors using PyTorch.

Each input is represented by a vector of 27 dimensions.

**3. Weight Initialization**

Initialized a trainable weight matrix:

\[
W \in \mathbb{R}^{27 \times 27}
\]

Total trainable parameters: 729.

**4. Forward Propagation**

Calculated logits using matrix multiplication:

\[
Logits = XW
\]

**5. Softmax**

Converted logits into probability distributions over the 27 possible next characters.

**6. Loss Calculation**

Used Cross-Entropy Loss to measure the difference between predicted probabilities and actual next characters.

**7. Backpropagation**

Used PyTorch Autograd to calculate gradients:

```python
loss.backward()
```

**8. Gradient Descent**

Updated the weight matrix using:

\[
W_{\text{new}}=W_{\text{old}}-\eta\nabla W
\]

Implemented the training loop explicitly rather than using a high-level training framework.

**9. Name Generation**

Implemented character-by-character name generation using Softmax probabilities and `torch.multinomial()`.

### Training Configuration

| Parameter | Value |
|---|---:|
| Dataset size | 32,033 names |
| Vocabulary size | 27 |
| Trainable parameters | 729 |
| Learning rate | 50 |
| Training iterations | 600 |
| Optimization | Full-batch Gradient Descent |
| Loss function | Cross-Entropy Loss |

### Results

| Metric | Value |
|---|---:|
| Final training loss | 2.4564 |
| Training accuracy | 22.78% |
| Maximum achievable training accuracy | 22.78% |

The maximum achievable accuracy is calculated by selecting the most frequent next character for each current character. Since the model only uses one previous character, its deterministic argmax accuracy has a fixed ceiling on this dataset.

### Key Learnings

- How a neural network can learn character transition probabilities.
- How one-hot encoding represents categorical inputs.
- How logits are transformed into probabilities.
- How Cross-Entropy Loss works.
- How backpropagation calculates gradients.
- How gradient descent updates trainable parameters.
- Why training accuracy can remain unchanged even when loss decreases.
- How model architecture and context length influence prediction capability.

---

## 3. Statistical vs Neural Bigram Model

| Component | Statistical Bigram | Neural Bigram |
|---|---|---|
| Learning method | Frequency counting | Gradient descent |
| Input | Character ID | One-hot vector |
| Parameters | Probability matrix | Weight matrix |
| Probability calculation | Count normalization | Softmax |
| Loss | NLL | Cross-Entropy |
| Optimization | Direct estimation | Backpropagation |
| Generation | Random sampling | Multinomial sampling |
| Context length | 1 | 1 |

Both approaches model:

\[
P(x_{t+1}\mid x_t)
\]

The neural implementation learns approximately the same transition behavior as the statistical implementation, but through trainable weights.

## 4. Future Extensions

The next stages of this project will extend language modeling beyond a single-character context.

### MLP Language Model
- Use multiple previous characters as context.
- Implement character embeddings.
- Add hidden layers and nonlinear activation functions.

### Self-Attention
- Understand Query, Key, and Value vectors.
- Implement scaled dot-product attention.
- Explore causal masking and multi-head attention.

### Transformer
- Combine self-attention and feed-forward layers.
- Implement positional embeddings, residual connections, and layer normalization.

### GPT From Scratch
- Build a decoder-only Transformer.
- Implement tokenization and causal language modeling.
- Train a small GPT model from randomly initialized weights.
- Generate and evaluate text.

## Files

| File | Description |
|---|---|
| `Statistical_Bigram_Model.ipynb` | Frequency-based character language model |
| `Neural_Bigram_Model.ipynb` | Neural network-based character language model |

---

**Current milestone:** Statistical and Neural Bigram Language Models implemented.

**Next milestone:** Build an MLP Language Model with a larger context window.
