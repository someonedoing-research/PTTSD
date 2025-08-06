class ImprovedBayesianLSTMConfig:
    """Configuration class for improved probabilistic LSTM with better uncertainty calibration."""
    
    def to_dict(self):
        return {key: getattr(self, key) for key in self.__annotations__}
    
    # random seed for reproducibility
    seed: int = 2025  # [42, 1337, 2025]
    
    # Basic training parameters
    batch_size: int = 10
    num_epochs: int = 50
    early_stopping_patience: int = 15
    learning_rate: float = 2e-4 # Reduced from 2e-4 for better stability
    shuffle: bool = True
    
    # Data parameters
    dataset_dir: str = "data/E-DAIC/"
    label_file: str = "data/E-DAIC/labels/detailed_labels.csv"  # NISQA_results.csv detailed_labels
    label_dim: int = 1
    sum_labels: bool = True
    label_per_utterance: bool = True
    
    # Sliding window parameters
    use_sliding_window: bool = False
    window_size: int = 10
    window_stride: int = 10
    
    # Model parameters
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_type: str = "sentence_transformer"
    hidden_dim: int = 200
    num_layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.3
    transform_targets: bool = True
    seq2seq: bool = True
    
    # DataLoader parameters
    pin_memory: bool = False
    prefetch_factor: int = 2
    persistent_workers: bool = True
    
    # Uncertainty calibration
    fixed_uncertainty_budget: bool = False  # Set to False for better calibration
    use_uncertainty_regularization: bool = False
    temporal_smooth_weight: float = 0.0      # Was 0.005, now 0.1
    diversity_weight: float = 0.00           # Was 0.005, now 0.05  
    calibration_weight: float = 0.3          # Was 0.05, now 0.3
    
    # Learning rate scheduling
    lr_scheduler: str = "cosine"  # Options: "cosine", "plateau", "one_cycle", "step", "none"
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
    distribution_type: str = "gaussian"  # Options: "gaussian", "student_t", "evidential"
    nll_alpha: float = 1.0    # Weight for the constant term
    nll_beta: float = 1.0     # Weight for the uncertainty penalty term (log std)
    nll_gamma: float = 0.5    # Weight for the prediction error term
    
    # Evidential learning parameters (when distribution_type="evidential")
    # edl_lambda_reg: float = 0.01    # Evidence regularization weight
    # edl_epsilon: float = 1e-6       # Numerical stability term
    # edl_use_prior: bool = True      # Whether to use prior evidence
    # edl_separate_outputs: bool = False  # Whether to separate aleatoric/epistemic
    uncertainty_conditioning: str = "minimal"  # "input_aware", "minimal", "full", "evidential"
    
    def __str__(self):
        """String representation of the config."""
        config_str = "ImprovedBayesianLSTMConfig:\n"
        for key in self.__annotations__:
            value = getattr(self, key)
            config_str += f"  {key}: {value}\n"
        return config_str