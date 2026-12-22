# LLM From Scratch

A hands-on journey into understanding and building Neural Networks, Language Models, Transformers, and GPT from scratch.

This repository documents my journey of implementing deep learning architectures and language models, starting from fundamental neural networks and gradually progressing towards building my own GPT model with randomly initialized weights.

The primary objective is not just to use existing pretrained models or high-level libraries, but to understand how these architectures work internally by implementing their core components, mathematical operations, training procedures, and evaluation techniques.

## Objectives

- Understand neural networks through practical implementation.
- Build statistical and neural language models from scratch.
- Understand how language models learn patterns from text.
- Implement embeddings, optimization, backpropagation, and attention mechanisms.
- Understand Transformer architecture in depth.
- Experiment with different Transformer architectures and depths.
- Eventually train a small GPT model from random initialization.

## Project Roadmap

### 01. Neural Networks

**Status: Completed**

Implemented a fully connected neural network from scratch using NumPy for handwritten digit classification.

Topics covered:
- MNIST dataset
- Weight and bias initialization
- Forward propagation
- ReLU activation
- Softmax activation
- Categorical Cross-Entropy Loss
- Backpropagation
- Gradient Descent
- Mini-batch training
- Model evaluation and prediction
- Saving and loading trained model parameters

**Architecture:**

Input (784) → Hidden Layer (128) → Hidden Layer (64) → Output (10)

**Results:**
- Training accuracy: 99.94%
- Test accuracy: 97.96%
- Incorrect test predictions: 204 / 10,000

### 02. Bigram Language Models

**Status: Completed**

Explored character-level language modelling using two approaches.

#### A. Statistical Bigram Model

Implemented using Python and NumPy.

Topics covered:
- Dataset preparation using the names dataset
- Character vocabulary creation
- Character-to-integer encoding
- Bigram frequency counting
- Transition probability matrix
- Probability-based character sampling
- Random name generation
- Negative Log-Likelihood (NLL)
- Perplexity

**Results:**
- Dataset: 32,033 names
- Vocabulary: 27 characters
- Context length: 1 character
- Total bigrams: 228,146
- Average NLL: 2.4540
- Perplexity: 11.635

#### B. Neural Bigram Model

Implemented using PyTorch with an explicitly written training loop.

Topics covered:
- Input-target pair preparation
- One-hot encoding
- Weight matrix initialization
- Forward propagation
- Logits and Softmax
- Cross-Entropy Loss
- Backpropagation using PyTorch Autograd
- Gradient Descent
- Full-batch training
- Character prediction
- Multinomial sampling for name generation

**Results:**
- Trainable parameters: 729
- Final training loss: 2.4564
- Training accuracy: 22.78%

### 03. MLP Language Model

**Status: Completed**

Implemented a Multi-Layer Perceptron language model that uses multiple previous characters as context instead of relying on only one character.

Topics covered:
- Context windows
- Character embeddings
- Embedding matrices
- Embedding concatenation
- Hidden layers
- Non-linear activation functions
- Forward propagation
- Backpropagation
- Mini-batch training
- Cross-Entropy Loss
- Model evaluation
- Autoregressive name generation

This implementation introduced the idea of learning meaningful character representations and using a fixed-size context window to predict the next character.

### 04. Self-Attention

**Status: Completed**

Implemented self-attention mechanisms to understand how tokens interact with one another and use contextual information.

Experiments covered:

#### A. Single-Head Self-Attention

- Token embeddings
- Positional embeddings
- Query, Key, and Value projections
- Attention score calculation
- Scaled dot-product attention
- Causal masking
- Attention-weight calculation
- Next-character prediction

#### B. Self-Attention with Feed-Forward Network

Extended the attention model by adding a feed-forward network.

Topics covered:
- Attention output transformation
- Feed-forward neural network
- Non-linear activation
- Feature dimension expansion and projection
- Training and evaluation

#### C. Multi-Head Self-Attention with Feed-Forward Network

Implemented multiple attention heads to allow the model to learn different relationships between tokens.

Topics covered:
- Multiple Query, Key, and Value projections
- Parallel attention heads
- Head concatenation
- Output projection
- Feed-forward network
- Character-level language modelling

### 05. Transformer Architecture

**Status: Completed**

Built a decoder-only Transformer language model by combining the concepts learned in the previous implementations.

Topics covered:
- Token embeddings
- Learnable positional embeddings
- Causal multi-head self-attention
- Query, Key, and Value
- Scaled dot-product attention
- Causal masking
- Feed-forward networks
- GELU activation
- Residual connections
- Layer normalization
- Pre-LayerNorm Transformer blocks
- Final LayerNorm
- Language model head
- Autoregressive text generation
- Training and evaluation

#### Transformer Experiments

Three separate models were trained using different numbers of Transformer blocks:

| Configuration | Transformer Blocks |
|---|---:|
| Model 1 | 1 |
| Model 2 | 2 |
| Model 3 | 4 |

**Common configuration:**
- Vocabulary size: 27
- Context length: 16
- Embedding dimension: 64
- Attention heads: 4
- Head dimension: 16
- Feed-forward dimension: 256
- Activation: GELU
- Dropout: 0.1
- Batch size: 64
- Training iterations: 50,000
- Optimizer: AdamW
- Learning rate: 0.0003

#### Results

| Metric | 1 Block | 2 Blocks | 4 Blocks |
|---|---:|---:|---:|
| Training Loss | 1.8003 | 1.7138 | 1.6225 |
| Validation Loss | 1.8365 | 1.7972 | 1.7658 |
| Test Loss | 1.8307 | 1.7871 | **1.7709** |
| Perplexity | 6.2380 | 5.9718 | **5.8760** |
| Test Accuracy | 42.21% | 43.80% | **44.42%** |

**Observation:**

Increasing the number of Transformer blocks improved the model's performance in these experiments. The 4-block model achieved the lowest test loss and perplexity, along with the highest test accuracy of 44.42%.

### 06. GPT From Scratch

**Status: Next Milestone**

The final objective is to build and train a small GPT-style language model from randomly initialized weights.

This implementation will be developed separately, building upon the concepts and experiments completed in the previous stages.

Planned topics:
- Tokenization
- Dataset preparation
- GPT architecture
- Decoder-only Transformer
- Causal language modelling
- Transformer blocks
- Training pipeline
- Loss optimization
- Autoregressive text generation
- Model evaluation
- Saving and loading model checkpoints
- Training on a larger text corpus using cloud GPUs

The goal is to understand and implement the complete GPT training pipeline rather than simply fine-tune an existing pretrained model.

## Tech Stack

- **Languages:** Python
- **Numerical Computing:** NumPy
- **Deep Learning:** PyTorch
- **Data Processing:** Pandas
- **Visualization:** Matplotlib
- **Development Environment:** Google Colab, Jupyter Notebook
- **Version Control:** Git, GitHub
- **Hardware:** CPU for smaller experiments; cloud GPU for larger models

## Repository Structure

```text
LLM-From-Scratch/
│
├── 01-Neural-Networks/
│   └── MNIST-Classification/
│       ├── MNIST_Neural_Network.ipynb
│       └── README.md
│
├── 02-Bigram-Language-Model/
│   ├── Statistical_Bigram_Model.ipynb
│   ├── Neural_Bigram_Model.ipynb
│   └── README.md
│
├── 03-MLP-Language-Model/
│   ├── MLP_Language_Model.ipynb
│   └── README.md
│
├── 04-Self-Attention/
│   ├── Self_Attention.ipynb
│   ├── Self_Attention_FeedForward.ipynb
│   ├── Multi_Head_Self_Attention.ipynb
│   └── README.md
│
├── 05-Transformer/
│   ├── Transformer_Language_Model.ipynb
│   ├── Transformer_2_Blocks.ipynb
│   ├── Transformer_4_Blocks.ipynb
│   └── README.md
│
├── 06-GPT/
│   └── (Upcoming GPT implementation)
│
└── README.md
```

*The repository structure may evolve as new implementations and experiments are added.*

## Learning Philosophy
Every project is approached through practical implementation.

Rather than directly relying on high-level abstractions, the goal is to understand the underlying mathematics, implement essential operations, train the models, and analyze their behaviour.

This journey is also inspired by **Andrej Karpathy's educational work**, particularly his [nanoGPT](https://github.com/karpathy/nanoGPT) project, which demonstrates how a GPT-style language model can be implemented and trained with a relatively compact codebase.

His approach to making deep learning concepts understandable through hands-on implementation motivates this project.

The goal is to learn from these foundational ideas, understand the architecture and training process at every stage, and eventually build my own GPT model from random initialization.

The journey follows a gradual progression:

**Neural Networks → Bigram Models → MLP → Self-Attention → Transformer → GPT**

Each stage builds upon concepts learned in the previous one.

## Progress

The foundational neural network and language modelling experiments are complete. Multiple attention architectures and decoder-only Transformer models have also been implemented and evaluated.

The next major milestone is implementing a GPT-style language model from random initialization.

**The ultimate goal: Build my own GPT model from scratch.**
