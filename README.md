# Neural Network Lab

[![CI](https://github.com/saveriobutright/numpy-neural-network-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/saveriobutright/numpy-neural-network-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A neural network library implemented from scratch with Python and NumPy.

The project focuses on the mathematical and software foundations behind neural
networks. Its components are developed incrementally, tested independently, and
documented as they are introduced. High-level machine learning frameworks are
reserved for later validation and benchmarking rather than for the core
implementation.

## Quick example

Train a single dense layer to learn `y = 2x + 1` from five data points. With Python 3.10+ and an activated virtual environment, install the library from this repository:

```bash
git clone https://github.com/saveriobutright/numpy-neural-network-lab.git
cd numpy-neural-network-lab
python -m pip install .
```

```python
import numpy as np

from neural_network_lab import (
    Dense,
    SGD,
    mean_squared_error,
    mean_squared_error_derivative,
    train_epoch,
)

inputs = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
targets = 2 * inputs + 1

layer = Dense(1, 1, seed=42)
optimizer = SGD(learning_rate=0.1)

losses = []
for _ in range(100):
    loss = train_epoch(
        layer,
        inputs,
        targets,
        mean_squared_error,
        mean_squared_error_derivative,
        optimizer,
        batch_size=len(inputs),
        shuffle=False,
    )
    losses.append(loss)

print(layer.forward(inputs).round(2).ravel())
# [-3. -1.  1.  3.  5.]
```

![Mean squared error decreases from 3.21 to 6.48 × 10⁻²⁰ across 100 training epochs](docs/images/training-loss.svg)

The plot uses the loss returned by each call to `train_epoch`. After 100 updates, the layer predicts `[-3, -1, 1, 3, 5]` to two decimal places. These results use the same five points as training data.

## Goals

- Understand forward propagation and backpropagation by implementing them.
- Build reusable, vectorized neural network components with NumPy.
- Verify mathematical properties and numerical behavior with automated tests.
- Compare the completed implementation with a professional deep learning
  framework.
- Produce reproducible experiments on synthetic and real datasets.

## Current Features

- Numerically stable sigmoid activation.
- Sigmoid derivative for backpropagation.
- ReLU activation with an explicit derivative convention at zero.
- Numerically stable Softmax activation for individual vectors and batches.
- Mean Squared Error loss and derivative with input-shape validation.
- Numerically stable Binary Cross-Entropy loss and derivative.
- Categorical Cross-Entropy for one-hot targets and batches.
- Simplified Softmax–CCE gradient with respect to logits.
- Vectorized operations for scalar, list, and NumPy array inputs.
- Automated tests for expected values, numerical stability, mathematical
  properties, probability normalization, and input validation.
- Dense layers with Xavier uniform initialization.
- Dense forward propagation for individual inputs and batches.
- Vectorized Dense backward propagation for input, weight, and bias gradients.
- Reproducible mini-batch iteration with optional shuffling and support for
  partial final batches.
- Stochastic Gradient Descent parameter updates with learning-rate validation.
- Momentum optimization with persistent, independent velocities for each layer.
- Adam optimization with bias-corrected moments and independent state
  for each layer.
- Single-layer mini-batch training epochs with pluggable losses and optimizers.
- Numerical gradient checks for Dense weights and biases using MSE,
  covering individual inputs and batches.

See the [numerical gradient checks](tests/test_gradient_checking.py) for how the Dense layer's analytical gradients are verified against finite differences.

## Project Structure

```text
NeuralNetworkLab/
|-- src/
|   `-- neural_network_lab/
|       |-- __init__.py
|       |-- activations.py
|       |-- layers.py
|       |-- losses.py
|       |-- optimizers.py
|       `-- training.py
|-- tests/
|   |-- test_activations.py
|   |-- test_gradient_checking.py
|   |-- test_layers.py
|   |-- test_losses.py
|   |-- test_optimizers.py
|   `-- test_training.py
|-- docs/images/training-loss.svg
|-- pyproject.toml
`-- README.md
```

## Development Setup

Python 3.10 or later is required.

Create and activate a virtual environment on Windows:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project and its development dependencies:

```bash
python -m pip install --editable ".[dev]"
```

Run the test suite:

```bash
python -m pytest
```

## Roadmap

- [x] Stable sigmoid activation and derivative
- [x] ReLU activation and derivative
- [x] Numerically stable Softmax activation with batch support
- [x] Loss functions
  - [x] Mean Squared Error and derivative
  - [x] Binary Cross-Entropy and derivative
  - [x] Categorical Cross-Entropy and Softmax integration
- [x] Dense layers and parameter initialization
- [x] Vectorized backpropagation
- [x] Single-layer mini-batch training
  - [x] Reproducible mini-batch iteration
  - [x] Parameter update training loop
- [x] Optimizers
  - [x] SGD
  - [x] Momentum
  - [x] Adam
- [x] Numerical gradient checking for Dense layers
- [ ] Experiments on synthetic datasets and Fashion MNIST
- [ ] Comparison with PyTorch
- [ ] Interactive training visualizations

## Project Status

Neural Network Lab is under active development. Features are documented as
they become implemented and covered by tests.

## License

This project is released under the [MIT License](LICENSE).
