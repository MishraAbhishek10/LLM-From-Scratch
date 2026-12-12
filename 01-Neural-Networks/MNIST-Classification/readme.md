# Handwritten Digit Classification Using Neural Networks

## Overview

This project implements a fully connected feedforward neural network from scratch using NumPy to classify handwritten digits from the MNIST dataset.

The primary objective is to understand the internal working of neural networks by implementing forward propagation, activation functions, loss calculation, backpropagation, and gradient descent without using high-level deep learning training frameworks.

TensorFlow/Keras is used only to download the MNIST dataset.

## Dataset

The MNIST dataset contains grayscale images of handwritten digits from 0 to 9.

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28
- Input features: 784 pixels
- Output classes: 10 digits

Each image is flattened into a 784-dimensional input vector and normalized to the range [0, 1].

## Neural Network Architecture

```text
Input Layer: 784 Neurons
        |
        v
Hidden Layer 1: 128 Neurons
        |
       ReLU
        |
        v
Hidden Layer 2: 64 Neurons
        |
       ReLU
        |
        v
Output Layer: 10 Neurons
        |
      Softmax
        |
        v
Predicted Digit (0-9)
```

## Implementation Details

### 1. Dataset Preparation
- Loaded MNIST using TensorFlow/Keras.
- Flattened images from 28 × 28 to 784 features.
- Normalized pixel values between 0 and 1.

### 2. Weight and Bias Initialization
- Initialized weights using scaled random values.
- Initialized biases with zeros.
- Used suitable initialization scales for ReLU and output layers.

### 3. Activation Functions

Implemented:
- ReLU for hidden layers.
- Softmax for output probability distributions.

### 4. Forward Propagation

Implemented the complete forward pass using NumPy matrix multiplication.

### 5. Loss Function

Implemented Categorical Cross-Entropy Loss to measure prediction errors.

### 6. Backpropagation

Manually derived and implemented gradients for:
- Output layer
- Second hidden layer
- First hidden layer

### 7. Optimization

Implemented Stochastic Gradient Descent using mini-batches.

Training configuration:
- Epochs: 10
- Batch size: 64
- Learning rate: 0.1

### 8. Model Evaluation

Evaluated predictions on the MNIST test dataset and inspected incorrectly classified images.

### 9. Model Persistence

Saved trained weights and biases using NumPy's `.npz` format.

## Results

| Metric | Result |
|---|---:|
| Training accuracy | 99.94%* |
| Test accuracy | 97.96% |
| Correct predictions | 9,796 / 10,000 |
| Incorrect predictions | 204
