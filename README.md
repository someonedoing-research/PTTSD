# Probabilistic LSTM Repository

This repository implements probabilistic LSTM models for sequence regression tasks, supporting uncertainty estimation using Gaussian and Student-t distributions. It includes training, evaluation, and visualization utilities.

## Features

- **Probabilistic LSTM Models**:
  - `ProbabilisticLSTMSeq2One`: Sequence-to-one regression with mean and standard deviation outputs.
  - `ProbabilisticLSTMSeq2Seq`: Sequence-to-sequence regression with mean, standard deviation, and optional degrees of freedom (Student-t).

- **Uncertainty Estimation**:
  - Gaussian and Student-t distributions.
  - Fixed uncertainty budget for normalized uncertainty.

- **Training and Evaluation**:
  - Flexible training loop with multiple loss functions (`nll`, `mse`, `mae`).
  - Early stopping and learning rate scheduling.
  - Metrics: MAE, RMSE, and NLL.

- **Visualization**:
  - Training/validation metrics over epochs.
  - Predictions with uncertainty bands.
  - Uncertainty vs. error correlation.

## Repository Structure

```
PTTSD/
├── preprocessing/                # Data preprocessing scripts
├── models/                       # Model definitions
├── utils/                        # Utility functions (e.g., early stopping, plotting)
├── prob_lstm.py                  # Main script for training and evaluation
├── ablation_study.py             # Ablation study experiments
├── uncertainty_analyzer.py       # Uncertainty analysis tools
```

## Requirements

- Python 3.8+
- PyTorch 1.10+
- Additional dependencies:
  - `numpy`
  - `pandas`
  - `matplotlib`
  - `seaborn`
  - `tqdm`
  - `sentence-transformers`
  - `transformers`

Install dependencies using:

```bash
pip install -r requirements.txt
```

## Usage

### Training a Probabilistic LSTM

```bash
python prob_lstm.py
```

### Evaluating the Model

```bash
python prob_lstm.py --evaluate
```

### Running Ablation Studies

```bash
python ablation_study.py
```

### Uncertainty Analysis

```bash
python uncertainty_analyzer.py
```