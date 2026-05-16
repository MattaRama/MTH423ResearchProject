# MTH423 Research Project: Handwritten Digit Recognition

This repository contains a PyTorch implementation of a simple neural network designed for handwritten digit recognition using the **EMNIST (Extended MNIST)** dataset. This project was developed as part of research for MTH423.

## Overview

The goal of this project is to explore the performance of basic feed-forward neural networks on handwritten digit classification tasks. The system utilizes a three-layer neural network (Input -> Hidden1 -> Hidden2 -> Output) and provides tools for training, evaluation, and detailed statistical analysis of the results.

## Project Structure

```text
├── emnist/               # EMNIST dataset files (ubyte format)
├── models/               # Directory for saved model weights and results
├── src/                  # Source code
│   ├── analyzer.py       # Runs training with multi-epoch analysis and results logging
│   ├── model.py          # Neural network architecture and data loading utilities
│   ├── plotting.py       # Visualizes training loss and accuracy metrics
│   ├── stats.py          # Basic statistical utilities
│   ├── test.py           # Evaluation script for a single model
│   ├── tester.py         # Hyperparameter exploration script
│   └── train.py          # Standard training script
├── requirements.txt      # Python dependencies
└── data_source.txt       # Links to the dataset sources
```

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch
- NumPy
- Matplotlib

### Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd handwritten_digit_recog
   ```

2. (Optional) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the EMNIST datasets into a subdirectory `emnist/`

## Usage

### 1. Dataset Preparation

Ensure the EMNIST dataset files are placed in the `emnist/` directory. The scripts expect the following files:

- `train-images-idx3-ubyte`
- `train-labels-idx1-ubyte`
- `test-images-idx3-ubyte`
- `test-labels-idx1-ubyte`

### 2. Training

To run a standard training session:

```bash
python src/train.py
```

This will save the model weights to `models/model.pth`.

### 3. Comprehensive Analysis

To run a training session that logs detailed metrics (loss, train/test accuracy) for each epoch:

```bash
python src/analyzer.py
```

This creates a new numbered subdirectory in `models/` containing the model checkpoints and a `results.json` file.

### 4. Evaluation

To test a specific model:

```bash
python src/test.py [path_to_model.pth]
```

If no path is provided, it defaults to `models/model.pth`.

### 5. Hyperparameter Exploration

To run multiple training sessions with different learning rates and log results for comparison:

```bash
python src/tester.py
```

### 6. Plotting Results

To visualize the metrics logged by `analyzer.py` or `tester.py`:

```bash
python src/plotting.py
```

## Neural Network Architecture

The `SimpleNeuralNetwork` (defined in `src/model.py`) consists of:

- **Input Layer**: 784 nodes (28x28 flattened images)
- **Hidden Layer 1**: 128 nodes with ReLU activation
- **Hidden Layer 2**: 64 nodes with ReLU activation
- **Output Layer**: 10 nodes (representing digits 0-9)

## Data Source

The EMNIST dataset used in this project can be found at:

- [NIST EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset)
- [Alternative GitHub Source](https://github.com/cvdfoundation/mnist)

## License

This project is licensed under the GNU General Public License Version 3 - see the [LICENSE](LICENSE) file for details.
