# MLP Language Model

A character-level language model built from scratch using **PyTorch**, trained on a dataset of 32,033 names. This model learns to predict the next character using a fixed context of three previous characters.

Unlike the Bigram Model, which considers only one previous character, this MLP uses a context of three characters to learn richer character-level patterns.

## Architecture

The model consists of three main components:

1. **Embedding Layer:** Converts each character into a learnable 10-dimensional vector.
2. **Hidden Layer:** Processes the concatenated embeddings through 100 neurons with ReLU activation.
3. **Output Layer:** Produces 27 logits representing the probability distribution over the vocabulary.

### Architecture Flow

```text
Input Context (3 characters)
          |
          v
   Embedding Layer
      27 × 10
          |
          v
 Concatenated Embeddings
       3 × 10 = 30
          |
          v
    Hidden Layer
    30 → 100
       ReLU
          |
          v
    Output Layer
     100 → 27
          |
          v
    Softmax / Probabilities
          |
          v
   Next Character Prediction
```

### Model Configuration

| Parameter | Value |
|---|---:|
| Vocabulary Size | 27 |
| Context Length | 3 |
| Embedding Dimension | 10 |
| Concatenated Input Dimension | 30 |
| Hidden Layer Neurons | 100 |
| Activation Function | ReLU |
| Output Neurons | 27 |
| Total Trainable Parameters | 6,097 |

### Training Configuration

| Parameter | Value |
|---|---:|
| Optimizer | Stochastic Gradient Descent (SGD) |
| Learning Rate | 0.1 |
| Batch Size | 64 |
| Training Steps | 10,000 |
| Loss Function | Cross-Entropy Loss |
| Framework | PyTorch |

## Dataset

- **Total Names:** 32,033
- **Vocabulary:** 27 characters (a–z and `.`)
- **Training Names:** 25,626
- **Validation Names:** 3,203
- **Test Names:** 3,204

The model learns from character sequences using a context length of three.

For example, given the name `emma`:

| Input Context | Target |
|---|---|
| `...` | e |
| `..e` | m |
| `.em` | m |
| `emm` | a |
| `mma` | . |

The `.` token represents the beginning or end of a name.

## Evaluation Results

### Training Performance

| Metric | Result |
|---|---:|
| Training Loss | 2.2021 |
| Training Accuracy | 31.54% |

### Validation Performance

| Metric | Result |
|---|---:|
| Validation Loss | 2.2144 |
| Validation Accuracy | 31.14% |

### Test Performance

| Metric | Result |
|---|---:|
| Test Loss | 2.2146 |
| Test Accuracy | 30.81% |

## Generated Names

After training, the model generates names character by character by sampling from its predicted probability distribution.

Some generated examples:

- meryadrielle
- anohaa
- riah
- kaynn
- sedaaritiell
- kalla
- lia
- joleya
- aina
- meg
- mag
- muel

These outputs demonstrate that the model has learned basic character-level patterns from the training dataset.

## Key Learnings

Through this implementation, I explored:

- Character-level language modeling.
- Context-based next-character prediction.
- Learnable character embeddings.
- Embedding concatenation.
- Fully connected neural networks.
- ReLU activation.
- Forward propagation and backpropagation.
- Cross-entropy loss and SGD optimization.
- Training, validation, and test evaluation.
- Autoregressive character generation.

## Implementation

The complete implementation is available in:

`MLP_Language_Model.ipynb`

## What's Next?

The MLP model is an important step toward understanding neural language models.

The next stage introduces **Self-Attention**, allowing the model to learn relationships between different positions in a sequence rather than relying only on a fixed context window.

The long-term goal is to build a **GPT model from random initialization**, implementing the Transformer architecture step by step.
