# Decoder-Only Transformer Language Model — From Scratch

A character-level language model built with PyTorch to understand and implement the core components of a decoder-only Transformer. The project trains three models with **1, 2, and 4 Transformer blocks** and compares their performance on a name-generation task.

The models are trained from random initialization on a dataset of names. They learn character patterns and generate new name-like sequences one character at a time.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Objectives](#project-objectives)
3. [Dataset](#dataset)
4. [Preprocessing and Encoding](#preprocessing-and-encoding)
5. [Model Configuration](#model-configuration)
6. [Transformer Architecture](#transformer-architecture)
7. [Mathematical Foundations](#mathematical-foundations)
8. [Training Procedure](#training-procedure)
9. [Experimental Results](#experimental-results)
10. [Comparison and Observations](#comparison-and-observations)
11. [Text Generation](#text-generation)
12. [Limitations and Future Improvements](#limitations-and-future-improvements)

---

## Project Overview

This project implements a small **decoder-only Transformer** for character-level language modelling.

Given a sequence of previously observed characters, the model predicts the next character. It learns this next-character prediction task from a collection of names.

Three model depths are evaluated:

- Transformer with 1 block
- Transformer with 2 blocks
- Transformer with 4 blocks

The models use the same dataset and training configuration so that the effect of increasing Transformer depth can be compared.

## Project Objectives

- Understand the internal components of a decoder-only Transformer.
- Implement causal multi-head self-attention.
- Understand why positional embeddings are needed.
- Implement Layer Normalization and residual connections.
- Build and train Transformer models with different numbers of blocks.
- Evaluate models using loss, perplexity, and accuracy.
- Generate new names autoregressively.

## Dataset

The project uses the `names.txt` dataset from Andrej Karpathy's `makemore` repository.

**Dataset source:** [karpathy/makemore](https://github.com/karpathy/makemore)

The dataset contains approximately **32,033 names**. Each line represents one name.

This is a character-level task: the model does not treat a complete name as one token. Instead, it learns to predict individual characters.

## Preprocessing and Encoding

### Vocabulary

The vocabulary contains 27 tokens:

- The 26 lowercase English letters (`a`–`z`)
- A special boundary token (`.`)

The boundary token marks the beginning and end of a name.

### Character-to-index mapping

Each character is mapped to an integer:

\[
\text{stoi}: \text{character} \rightarrow \text{integer}
\]

The reverse mapping converts an integer back to its character:

\[
\text{itos}: \text{integer} \rightarrow \text{character}
\]

### Training examples

A name is represented with boundary tokens. For example:

```text
. a b h i . 
```

The training task is to predict the next character from the preceding context:

```text
Input:  . a b h i
Target: a b h i .
```

The dataset is divided into training, validation, and test splits. The training split updates model parameters, the validation split is used to monitor generalization during training, and the test split is used for final evaluation.

---

## Model Configuration

The following configuration is shared by the three experiments.

| Hyperparameter | Value |
|---|---:|
| Vocabulary size | 27 |
| Context length (`block_size`) | 16 |
| Embedding dimension (`d_model`) | 64 |
| Number of attention heads | 4 |
| Dimension per attention head | 16 |
| Feed-forward hidden dimension | 256 |
| Activation function | GELU |
| Dropout | 0.1 |
| Batch size | 64 |
| Training iterations | 50,000 |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Initialization | Random |

The only architectural variable changed between the three experiments is the number of Transformer blocks.

---

## Transformer Architecture

### High-level architecture

```text
Input Character Indices
          |
          v
    Token Embedding
          |
          + <--- Learnable Positional Embedding
          |
          v
   Transformer Block(s)
   (1, 2, or 4 blocks)
          |
          v
     Final LayerNorm
          |
          v
       LM Head
          |
          v
   Character Logits
      (B, T, 27)
          |
          v
   Next-character prediction
```

Here, `B` is the batch size, `T` is the sequence length, and 27 is the vocabulary size.

### Token Embedding

Each input character is converted into a dense vector of size 64.

For a batch of token indices:

\[
X_{\text{token}} \in \mathbb{R}^{B \times T \times 64}
\]

### Positional Embedding

Self-attention does not inherently encode the order of tokens. A learnable positional embedding is therefore added to the token embedding.

\[
X = E_{\text{token}} + E_{\text{position}}
\]

Both embeddings have compatible dimensions, so they can be added element-wise.

### Transformer Block

Each block follows a **Pre-LayerNorm** structure and contains:

1. Layer Normalization
2. Causal Multi-Head Self-Attention
3. Residual connection
4. Layer Normalization
5. Feed-Forward Network
6. Residual connection

```text
                  Input x
                     |
             +-------+----------------------+
             |                              |
             v                              |
          LayerNorm                         |
             |                              |
             v                              |
   Causal Multi-Head Attention              |
             |                              |
             +---------- Add <--------------+
                     |
                     v
                    x1
                     |
             +-------+----------------------+
             |                              |
             v                              |
          LayerNorm                         |
             |                              |
             v                              |
        Feed-Forward                        |
             |                              |
             +---------- Add <--------------+
                     |
                     v
                  Output
```

The block preserves the input shape:

\[
(B,T,64) \rightarrow (B,T,64)
\]

This makes it possible to stack multiple blocks.

### Causal Multi-Head Self-Attention

The attention layer uses four heads. Each head has a dimension of 16:

\[
d_{\text{head}} = \frac{64}{4} = 16
\]

Each head learns different relationships between characters. The outputs of all heads are concatenated and passed through an output projection.

Causal masking ensures that a position cannot attend to future positions. This is essential for autoregressive next-character prediction.

### Feed-Forward Network

The feed-forward network is applied independently at every sequence position:

\[
64 \rightarrow 256 \rightarrow 64
\]

GELU is used as the activation function between the two linear layers.

### Final Layer Normalization and Language Model Head

After the final Transformer block, a LayerNorm is applied. A linear language-model head maps each 64-dimensional hidden state to 27 vocabulary logits:

\[
(B,T,64) \rightarrow (B,T,27)
\]

The logits represent the model's unnormalized scores for the next character.

---

## Mathematical Foundations

### 1. Token and positional embeddings

Let \(t_i\) be the token index at position \(i\). The input representation is:

\[
x_i = E_{\text{token}}[t_i] + E_{\text{position}}[i]
\]

where both embedding vectors have dimension \(d_{\text{model}}=64\).

### 2. Query, Key, and Value

For an input representation \(X\), learned linear projections produce Query, Key, and Value matrices:

\[
Q = XW_Q + b_Q
\]

\[
K = XW_K + b_K
\]

\[
V = XW_V + b_V
\]

Queries and keys determine attention scores. Values contain the information that is combined using those scores.

### 3. Scaled Dot-Product Attention

The attention scores are computed using the dot product between queries and keys:

\[
S = \frac{QK^\top}{\sqrt{d_k}}
\]

The scores are scaled by \(\sqrt{d_k}\) to help keep their magnitude controlled.

The attention weights are obtained using softmax:

\[
A = \operatorname{softmax}(S)
\]

The attention output is:

\[
\operatorname{Attention}(Q,K,V)=AV
\]

### 4. Causal Masking

A causal mask prevents a token from attending to positions after itself.

\[
M_{ij} =
\begin{cases}
0 & \text{if } j \leq i \\
-\infty & \text{if } j > i
\end{cases}
\]

The masked attention operation becomes:

\[
A =
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}} + M
\right)
\]

The softmax assigns zero probability to future positions because their scores are set to negative infinity.

### 5. Multi-Head Self-Attention

For four attention heads:

\[
\operatorname{head}_i =
\operatorname{Attention}(Q_i,K_i,V_i)
\]

The head outputs are concatenated and projected:

\[
\operatorname{MHA}(X) =
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_4)W_O+b_O
\]

Each head has 16 dimensions, so concatenation produces a 64-dimensional representation.

### 6. Layer Normalization

For a feature vector \(x\), LayerNorm normalizes across its feature dimension:

\[
\mu = \frac{1}{d}\sum_{i=1}^{d}x_i
\]

\[
\sigma^2 = \frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2
\]

\[
\operatorname{LayerNorm}(x)
=
\gamma \odot
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\beta
\]

Here, \(\gamma\) and \(\beta\) are learnable parameters and \(\epsilon\) is a small constant for numerical stability.

### 7. Residual Connections

The first residual connection adds the attention output to the original input:

\[
x_1 = x + \operatorname{MHA}(\operatorname{LN}(x))
\]

The second residual connection adds the feed-forward output:

\[
x_2 = x_1 + \operatorname{FFN}(\operatorname{LN}(x_1))
\]

Residual connections provide a direct path for information and gradients through the block.

### 8. Feed-Forward Network

The feed-forward network expands the feature dimension from 64 to 256, applies GELU, and projects it back to 64:

\[
\operatorname{FFN}(x)
=
W_2\operatorname{GELU}(W_1x+b_1)+b_2
\]

where:

\[
W_1 \in \mathbb{R}^{64 \times 256},
\qquad
W_2 \in \mathbb{R}^{256 \times 64}
\]

The exact matrix orientation depends on the linear-layer convention used by the framework.

### 9. Cross-Entropy Loss

The model produces logits for each target character. Cross-entropy measures the difference between the predicted probability distribution and the correct next character.

For \(N\) prediction targets:

\[
\mathcal{L}
=
-\frac{1}{N}
\sum_{i=1}^{N}
\log p_\theta(y_i \mid x_i)
\]

Training minimizes this loss by updating the model parameters.

### 10. Perplexity

Perplexity is the exponential of the average cross-entropy loss:

\[
\operatorname{Perplexity} = e^{\mathcal{L}}
\]

Lower perplexity indicates that the model is, on average, less uncertain about the next character.

### 11. Autoregressive generation

The model predicts one character at a time. The newly generated character is appended to the context and used to predict the next character.

\[
P(x_1,\ldots,x_n)
=
\prod_{t=1}^{n}
P(x_t \mid x_1,\ldots,x_{t-1})
\]

Generation continues until the end token (`.`) is produced or the maximum generation length is reached.

---

## Training Procedure

The training process follows these steps:

1. Sample a batch of character sequences and their next-character targets.
2. Pass the input tokens through token and positional embeddings.
3. Process the representations through the configured number of Transformer blocks.
4. Apply the final LayerNorm and language-model head.
5. Calculate cross-entropy loss against the target characters.
6. Backpropagate the loss.
7. Update model parameters using AdamW.
8. Periodically evaluate training and validation loss.

All three models were trained for 50,000 iterations with the same core hyperparameters.

---

## Experimental Results

The following values are the final metrics reported at the end of training and evaluation.

### Final training and validation metrics

| Metric | 1 Block | 2 Blocks | 4 Blocks |
|---|---:|---:|---:|
| Final training loss | 1.8003 | 1.7138 | 1.6225 |
| Final validation loss | 1.8365 | 1.7972 | 1.7658 |

### Test metrics

| Metric | 1 Block | 2 Blocks | 4 Blocks |
|---|---:|---:|---:|
| Test loss | 1.8307 | 1.7871 | **1.7709** |
| Test perplexity | 6.2380 | 5.9718 | **5.8760** |
| Test accuracy | 42.21% | 43.80% | **44.42%** |

---

## Comparison and Observations

### Effect of increasing the number of blocks

The test results show a consistent improvement as the number of Transformer blocks increases.

- The 2-block model improves test accuracy from 42.21% to 43.80%.
- The 4-block model improves test accuracy further to 44.42%.
- Test loss and perplexity decrease as model depth increases.
- The final training loss also decreases with additional blocks.

### Accuracy improvement

From 1 block to 4 blocks:

\[
44.42\%-42.21\%=2.21
\]

This is an improvement of **2.21 percentage points** in test accuracy.

### Interpretation

Adding Transformer blocks gives the model more sequential processing capacity. Each block can refine the character representations using attention and feed-forward transformations.

In these experiments, the deeper models perform better on the held-out test set. This does not mean that adding more blocks will always improve performance: deeper models also increase computation and may require changes to training settings or regularization.

---

## Text Generation

After training, the model generates names autoregressively:

1. Start with the boundary token (`.`).
2. Run the current context through the model.
3. Convert the final-position logits into probabilities.
4. Sample the next character.
5. Append the sampled character to the context.
6. Stop when the end token is generated or the generation limit is reached.

Temperature can be used to control sampling randomness:

\[
p_i =
\frac{\exp(z_i/T)}
{\sum_j \exp(z_j/T)}
\]

where \(z_i\) is a logit and \(T\) is the temperature. Lower temperatures generally make sampling more conservative, while higher temperatures produce more varied outputs.

*Generated-name examples can be added here after recording the outputs from each of the three trained models.*

---

## Limitations and Future Improvements

This project is an educational, character-level Transformer trained on a relatively small dataset. It is not intended to compete with large language models.

Possible next steps:

- Add and compare more Transformer blocks.
- Experiment with different embedding dimensions and attention-head counts.
- Tune learning rate, dropout, and batch size.
- Add learning-rate scheduling and checkpoint selection using validation loss.
- Compare generation strategies and sampling temperatures.
- Track parameter counts, training time, and memory use for each model.
- Extend the implementation toward a more complete GPT-style model and train it on a larger text corpus.

---

## Conclusion

This project demonstrates the implementation and training of decoder-only Transformer language models from random initialization.

By training models with 1, 2, and 4 Transformer blocks under the same core configuration, the experiments show how model depth affects character-level language modelling. The 4-block model achieved the best reported test results, with a test loss of **1.7709**, perplexity of **5.8760**, and accuracy of **44.42%**.

The project provides a practical foundation for moving toward a GPT-style language model.
