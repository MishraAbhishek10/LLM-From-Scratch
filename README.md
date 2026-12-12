# LLM From Scratch

A hands-on journey into understanding and building Neural Networks, Language Models, Transformers, and GPT from scratch.

This repository documents my journey of implementing deep learning architectures and language models, starting from the fundamentals and gradually progressing towards building my own GPT model with randomly initialized weights.

The primary objective is not just to use existing pretrained models or high-level libraries, but to understand how these architectures work internally by implementing their core components, training procedures, and mathematical operations.

## Objectives

- Understand neural networks through practical implementation.
- Build statistical and neural language models from scratch.
- Understand how language models learn patterns from text.
- Implement embeddings, optimization, backpropagation, and attention mechanisms.
- Understand Transformer architecture in depth.
- Eventually train a small GPT model from random initialization.

## Project Roadmap

### 01. Neural Networks

**Status: Completed**

Implementing a fully connected neural network from scratch using NumPy for handwritten digit classification.

Topics covered:
- MNIST dataset
- Forward propagation
- Weight and bias initialization
- ReLU activation
- Softmax activation
- Categorical Cross-Entropy Loss
- Backpropagation
- Gradient Descent
- Mini-batch training
- Model evaluation and prediction
- Saving trained model parameters

**Architecture:**

Input (784) → Hidden Layer (128) → Hidden Layer (64) → Output (10)

**Results:**
- Training accuracy: 99.94% (evaluated on 10,000 training samples)
- Test accuracy: 97.96%
- Incorrect test predictions: 204 / 10,000

### 02. Bigram Language Models

**Status: Core implementations completed**

Exploring character-level language modeling using two approaches.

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
- Training iterations: 600
- Learning rate: 50
- Final training loss: 2.4564
- Training accuracy: 22.78%

### 03. MLP Language Model

**Status: Planned**

Building a Multi-Layer Perceptron (MLP) based language model that uses multiple previous characters as context instead of relying on only one character.

Planned topics:
- Context windows
- Character embeddings
- Embedding matrices
- Hidden layers
- Non-linear activation functions
- Forward propagation and backpropagation
- Training and evaluation
- Name generation

### 04. Self-Attention

**Status: Planned**

Implementing the self-attention mechanism to understand how tokens interact with one another and use contextual information.

Planned topics:
- Query, Key, and Value vectors
- Attention scores
- Scaled dot-product attention
- Causal masking
- Multi-head attention

### 05. Transformer Architecture

**Status: Planned**

Building the Transformer architecture by combining the components learned in previous projects.

Planned topics:
- Token embeddings
- Positional embeddings
- Multi-head self-attention
- Feed-forward networks
- Residual connections
- Layer normalization
- Transformer blocks

### 06. GPT From Scratch

**Status: Planned**

The final objective is to build and train a small GPT-style language model from randomly initialized weights.

Planned topics:
- Tokenization
- GPT architecture
- Decoder-only Transformer
- Causal language modeling
- Training pipeline
- Loss optimization
- Text generation
- Model evaluation
- Training on a larger text corpus using cloud GPUs

## Tech Stack

- **Languages:** Python
- **Numerical Computing:** NumPy
- **Deep Learning:** PyTorch
- **Visualization:** Matplotlib
- **Development Environment:** Google Colab, Jupyter Notebook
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
│
├── 04-Self-Attention/
│
├── 05-Transformer/
│
├── 06-GPT/
│
└── README.md
```

*The repository structure will evolve as new implementations are added.*

## Learning Philosophy

Every project is approached through practical implementation.

Rather than directly relying on high-level abstractions, the goal is to understand the underlying mathematics, implement the essential operations, train the models, and analyze their behavior.

The implementations will gradually evolve from simple neural networks to modern language models.

## Progress

This repository is actively evolving. Completed implementations, experiments, results, and future milestones will be documented as the journey progresses.

**The ultimate goal: Build my own GPT model from scratch.**
