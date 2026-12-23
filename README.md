# Manual Neural Network Backpropagation

A small, from-scratch neural network project that makes backpropagation visible. The notebook starts with a scalar computational graph, adds automatic gradient calculation, and builds a multilayer perceptron (MLP) that learns a tiny toy dataset using gradient descent.

The goal is to understand how gradients move through a network. The project uses a custom Python `Value` class for its own forward and backward passes; PyTorch appears later as a comparison.

## What’s inside

`ManualNN-Backprop.ipynb` is the project notebook. It walks through:

1. A scalar `Value` type that tracks operations and their inputs.
2. Derivatives worked out by hand on a small expression.
3. A `tanh` neuron and the chain rule applied step by step.
4. Automatic backpropagation using a topological ordering of the computation graph.
5. A PyTorch autograd comparison for the same neuron.
6. `Neuron`, `Layer`, and `MLP` classes built on the custom `Value` type.
7. A mean-squared-error-style loss and gradient descent on four examples.

The notebook also includes optional computation-graph diagrams, which show each value, operation, and gradient.

## Run it

Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab and run the cells from top to bottom.

For a local Python environment, install the notebook’s dependencies:

```bash
python -m pip install jupyter numpy matplotlib graphviz torch
```

Graph diagrams need both the Python `graphviz` package and the Graphviz system program (`dot`) installed and available on your `PATH`. PyTorch is only used in the comparison section; the custom autograd engine and MLP are implemented with Python and do not use PyTorch for training.

## How learning works here

Each `Value` stores a number, a gradient, and references to the values that produced it. Arithmetic and activation operations record local backward rules. Calling `backward()` walks the graph in reverse topological order and accumulates gradients from the output to the inputs.

The MLP then repeats three steps:

```text
forward pass → compute loss → backpropagate gradients → update parameters
```

Its sample architecture is `3 → 4 → 4 → 1`, with `tanh` activations. It trains on four hand-written input/target pairs for 20 updates. The loss is the **sum** of squared errors across those examples, despite the notebook’s MSE heading.

## Project scope

This is an educational implementation, not a general-purpose deep learning library. It operates on scalar values, uses a small fixed toy dataset, and keeps the implementation focused on the mechanics of the chain rule and gradient descent. Random initial weights mean the exact loss values can vary between runs.

## Suggested walkthrough

Start with the `Value` class and the first hand-calculated gradient example. Then follow the single-neuron section and compare the manual derivatives with `Value.backward()`. The MLP section reuses that same engine, so the final training loop connects the earlier pieces into a complete learning example.
