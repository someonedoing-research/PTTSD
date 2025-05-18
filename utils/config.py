from dataclasses import dataclass

@dataclass
class LSTMBaselineConfig:
    def to_dict(self):
        return {key: getattr(self, key) for key in self.__annotations__}
    model_name: str = "lstm_baseline"
    num_epochs: int = 50
    patience: int = 15
    batch_size: int = 10
    n_classes: int = 1
    learning_rate: float = 1e-3
    embed_dim: int = 384   # dimension of embeddings
    hidden_dim: int = 200  # Anupama et al. (2019) params
    lstm_num_layers: int = 2  # Anupama et al. (2019) params
    lstm_bidirectional: bool = True
    num_outputs: int = 1   # e.g. for sum of PHQ-8
    dropout: float = 0.3
    sum_labels: bool = True  # whether to sum the labels or not
    label_per_utterance: bool = True  # whether to replicate the sum label for each utterance or not
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"  # the sentence transformer model name
    model_type: str = "sentence_transformer"  # the type of model to use for feature extraction: transformer or sentence_transformer

@dataclass
class BayesianLSTMConfig:
    def to_dict(self):
        return {key: getattr(self, key) for key in self.__annotations__}
    
    # random seed for reproducibility
    seed: int = 2025  # [42, 1337, 2025]
    
    # Basic training parameters
    batch_size: int = 10
    num_epochs: int = 50
    early_stopping_patience: int = 15
    learning_rate: float = 2e-4
    shuffle: bool = True
    
    # Data parameters
    dataset_dir: str = "data/"
    label_file: str = "/proj/berzelius-fschm/audio-video-analysis/data/labels/detailed_lables.csv" # NISQA_results.csv detailed_labels
    label_dim: int = 1
    sum_labels: bool = True
    label_per_utterance: bool = True
    
    # Model parameters
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_type: str = "sentence_transformer"
    hidden_dim: int = 200
    num_layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.3
    transform_targets: bool = True
    
    # DataLoader parameters
    pin_memory: bool = False
    prefetch_factor: int = 2
    persistent_workers: bool = True
    
    # Probabilistic parameters
    fixed_uncertainty_budget: bool = False # Time-based uncertainty budget
    time_factor: float = 0.5    # For time-proportional uncertainty
    
    # Learning rate scheduling
    lr_scheduler: str = "none"  # Options: "cosine", "plateau", "one_cycle", "step", "none"
    min_lr: float = 1e-4          # Minimum learning rate for schedulers
    lr_patience: int = 5          # Patience for ReduceLROnPlateau
    lr_factor: float = 0.5        # Factor by which to reduce LR on plateau
    lr_step_size: int = 15        # Epochs per step for StepLR
    lr_gamma: float = 0.1         # Multiplier for StepLR
    lr_warmup_epochs: int = 5     # Warmup epochs for OneCycleLR
    lr_pct_start: float = 0.3     # Percentage of cycle for LR increase in OneCycleLR
    
    # Loss function parameters
    loss_type: str = "nll"  # Options: "nll" (Gaussian NLL), "mse" (Mean Squared Error), "mae" (Mean Absolute Error)
    
    # Distribution parameters
    distribution_type: str = "gaussian"  # Options: "gaussian", "student_t"
    nll_alpha: float = 1.0    # Weight for the constant term
    nll_beta: float = 1.0     # Weight for the uncertainty penalty term (log std)
    nll_gamma: float = 0.1    # Weight for the prediction error term
    
@dataclass
class TextSeqTSTransformerConfig:
    def to_dict(self):
        return {key: getattr(self, key) for key in self.__annotations__}
    batch_size: int = 10
    num_epochs: int = 50
    early_stopping_patience: int = 15
    learning_rate: float = 2e-4
    shuffle: bool = True
    dataset_dir: str = "data/"
    label_file: str = "/proj/berzelius-fschm/audio-video-analysis/data/labels/NISQA_results.csv"
    ctx_len: int = 128
    label_dim: int = 1
    sum_labels: bool = True
    label_per_utterance: bool = True
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_type: str = "sentence_transformer"
    d_model: int = 64
    nhead: int = 4
    num_encoder_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.3
    autoregressive: bool = True
    # teacher_forcing_ratio: float = 0.5 # if autoregressive is True, this is the ratio of teacher forcing to use in training
    # tfr_decay_rate: float = 0.1 # if autoregressive is True, this is the decay rate for the teacher forcing ratio
    # min_tfr: float = 0.0 # if autoregressive is True, this is the minimum teacher forcing ratio to use in training
    transform_targets: bool = True # if True, the targets are log transformed to the same shape as the input
    pin_memory: bool = False
    prefetch_factor: int = 2
    persistent_workers: bool = True
    loss_fn: str = "nll" # loss function to use for training ("nll", "reg", "budget")
    lambda_regularization: float = 0.7 # weight for the regularization term in the loss function
    fixed_uncertainty_budget: bool = False # if True, the uncertainty budget is normalized to 1 across the sequence (batch sample)