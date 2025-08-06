# PTTSD (Probabilistic Temporal Transformer Sequence Decoder)

This repository implements the PTTSD architecture - a probabilistic LSTM-based model for temporal sequence regression tasks with uncertainty estimation. The model supports both sequence-to-sequence and sequence-to-one prediction modes with multiple uncertainty distributions.

## Features

- **PTTSD Architecture**:
  - `ProbabilisticLSTM`: Unified model supporting both seq2seq and seq2one modes
  - Bidirectional LSTM backbone with probabilistic output layers
  - Flexible uncertainty conditioning and distribution selection

- **Multiple Uncertainty Distributions**:
  - **Gaussian**: Mean and variance estimation
  - **Student-t**: Mean, variance, and degrees of freedom for heavy-tailed uncertainty
  - **Evidential**: Deep evidential regression for epistemic/aleatoric uncertainty decomposition

- **Advanced Training Features**:
  - Multiple loss functions: NLL, MSE, MAE with distribution-specific implementations
  - Evidential regression loss with uncertainty regularization
  - Temporal smoothness and diversity regularization
  - Advanced learning rate scheduling (Cosine, OneCycle, Plateau, Step)
  - Early stopping with comprehensive metrics tracking

- **Comprehensive Evaluation**:
  - Uncertainty calibration analysis
  - Prediction visualization with uncertainty bands
  - Temporal uncertainty dynamics analysis
  - Correlation analysis between uncertainty and prediction errors

## Repository Structure

```
PTTSD/
├── models/                       # Model architectures
│   ├── pttsd.py                 # Main PTTSD model implementation
│   ├── ablation_models.py       # Models for ablation studies
│   ├── baseline_lstm.py         # Baseline LSTM for comparison
│   └── model_utils.py           # Model utility functions
├── preprocessing/                # Data preprocessing and loading
│   ├── SequenceTextualEDAICDataset.py  # Dataset implementation
│   ├── data_preprocessing.py    # Data preprocessing utilities
│   ├── trim_audio_files.py      # Audio processing utilities
│   └── whisper_transcription.py # Speech transcription utilities
├── utils/                        # Utility functions and configurations
│   ├── pttsd_config.py         # Configuration management
│   ├── distributions.py        # Probability distributions and loss functions
│   ├── visualization.py        # Plotting and visualization utilities
│   ├── early_stopping.py       # Early stopping implementation
│   ├── metrics.py              # Evaluation metrics
│   └── plot_utils.py           # Additional plotting utilities
├── train_pttsd.py               # Main training script
├── ablation_study.py            # Ablation study experiments
├── uncertainty_analyzer.py      # Uncertainty analysis tools
└── README.md                    # This file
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
  - `torchinfo` (for model summaries)

Install dependencies using:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn tqdm sentence-transformers transformers torchinfo
```

## Usage

### Training a PTTSD Model

The main training script supports extensive configuration options:

```bash
python train_pttsd.py
```

Key configuration options (modify in `utils/pttsd_config.py`):
- **Model Architecture**: Hidden dimensions, layers, bidirectional LSTM
- **Training Mode**: `seq2seq=True` for sequence-to-sequence, `seq2seq=False` for sequence-to-one
- **Uncertainty Distribution**: `gaussian`, `student_t`, or `evidential`
- **Loss Function**: `nll`, `mse`, or `mae`
- **Learning Rate Scheduling**: `cosine`, `plateau`, `one_cycle`, or `step`

### Model Configuration

```python
from utils.pttsd_config import ImprovedBayesianLSTMConfig

cfg = ImprovedBayesianLSTMConfig()
cfg.hidden_dim = 128
cfg.num_layers = 2
cfg.distribution_type = "gaussian"  # or "student_t", "evidential"
cfg.seq2seq = True  # or False for seq2one mode
cfg.loss_type = "nll"  # or "mse", "mae"
```

### Advanced Features

**Evidential Uncertainty**:
```python
cfg.distribution_type = "evidential"
cfg.temporal_smooth_weight = 0.005
cfg.diversity_weight = 0.005
cfg.calibration_weight = 0.05
```

**Learning Rate Scheduling**:
```python
cfg.lr_scheduler = "one_cycle"  # Advanced scheduling
cfg.lr_warmup_epochs = 5
cfg.lr_pct_start = 0.3
```

### Running Experiments

**Ablation Studies**:
```bash
python ablation_study.py
```

**Uncertainty Analysis**:
```bash
python uncertainty_analyzer.py
```

## Model Architecture

The PTTSD model consists of:

1. **Embedding Layer**: Processes input sequences
2. **Bidirectional LSTM**: Captures temporal dependencies
3. **Probabilistic Output Layers**: 
   - Mean prediction head
   - Uncertainty estimation head(s)
   - Optional degrees of freedom head (Student-t)
4. **Distribution-Specific Loss Functions**:
   - Gaussian NLL with regularization
   - Student-t NLL for heavy-tailed uncertainty
   - Evidential regression loss with epistemic/aleatoric decomposition

## Output and Visualization

The training script automatically generates:
- **Training History**: Comprehensive metrics saved to CSV
- **Model Checkpoints**: Best model weights with early stopping
- **Prediction Plots**: Uncertainty bands and calibration analysis
- **Uncertainty Analysis**: Temporal dynamics and correlation plots
- **Configuration Files**: JSON configuration for reproducibility

Results are saved to timestamped directories in `training_runs/`.

## Version 2.0 Improvements (July 2025)

This major release introduces significant architectural and functionality improvements:

### New Features
- **Unified PTTSD Architecture**: Single model supporting both seq2seq and seq2one modes
- **Evidential Deep Learning**: Full epistemic/aleatoric uncertainty decomposition
- **Advanced Regularization**: Temporal smoothness, diversity, and calibration constraints
- **Comprehensive Visualization**: Enhanced plotting with uncertainty analysis
- **Flexible Configuration**: Centralized config system with extensive options

### Performance Enhancements
- **Improved Training Stability**: Better gradient clipping and loss scaling
- **Advanced Schedulers**: OneCycle and Cosine Annealing learning rate schedules
- **Memory Efficiency**: Optimized tensor operations and masking
- **Robust Evaluation**: Enhanced metrics calculation with proper masking

### Code Quality
- **Modular Design**: Clean separation of concerns across modules
- **Type Safety**: Improved error handling and validation
- **Documentation**: Comprehensive docstrings and examples
- **Reproducibility**: Seed management and configuration tracking