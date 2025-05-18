import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import copy
from datetime import datetime
from tqdm import tqdm
import random

from utils.early_stopping import EarlyStopping
from utils.distributions import (
    gaussian_nll, student_t_nll, create_padding_mask,
    GaussianDistribution, StudentTDistribution
)

class ProbabilisticLSTMSeq2One(nn.Module):
    """
    A probabilistic LSTM regressor that outputs mean and standard deviation.
    Expects an input shape: [batch_size, seq_len, embed_dim].
    Outputs mean and standard deviation.
    """
    def __init__(self, embed_dim=384, hidden_dim=128, num_outputs=1, dropout=0.0, fixed_uncertainty_budget=False):
        super().__init__()
        self.fixed_uncertainty_budget = fixed_uncertainty_budget
        
        # Regular LSTM for sequence encoding
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        
        # Output layers for mean and standard deviation
        self.mean_layer = nn.Linear(hidden_dim, num_outputs)
        self.std_layer = nn.Linear(hidden_dim, num_outputs)

    def forward(self, x):
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor [batch_size, seq_len, embed_dim]
            
        Returns:
            mean: tensor of shape [batch_size, num_outputs]
            std: tensor of shape [batch_size, num_outputs]
        """
        # Pass entire sequence through the LSTM
        lstm_out, (h, c) = self.lstm(x)
        
        # Take the last time step
        last_hidden = lstm_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # Optional dropout
        dropped = self.dropout(last_hidden)
        
        # Get mean and standard deviation
        mean = self.mean_layer(dropped)
        std = F.softplus(self.std_layer(dropped)) + 1e-6  # Ensure positive std
        
        # Apply fixed uncertainty budget if requested
        if self.fixed_uncertainty_budget:
            # Normalize std to sum to 1 for each batch
            std_sum = std.sum(dim=1, keepdim=True)
            std = std / std_sum.clamp(min=1e-8)
        
        return mean, std

class ProbabilisticLSTMSeq2Seq(nn.Module):
    def __init__(self, embed_dim=384, hidden_dim=50, num_layers=2, bidirectional=True, 
                 num_outputs=1, dropout=0.3, fixed_uncertainty_budget=False,
                 distribution_type="gaussian"):
        super().__init__()
        self.fixed_uncertainty_budget = fixed_uncertainty_budget
        self.bidirectional = bidirectional
        self.distribution_type = distribution_type.lower()  # "gaussian" or "student_t"
        num_directions = 2 if bidirectional else 1
        self.hidden_size = hidden_dim * num_directions
        
        # LSTM and attention layers (unchanged)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size, 
            num_heads=4,
            batch_first=True,
            dropout=dropout
        )
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout * 0.4)
        
        # Mean and std networks (unchanged)
        self.mean_net = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size//2),
            nn.ReLU(),
            self.dropout2,
            nn.Linear(self.hidden_size//2, num_outputs)
        )
        
        self.std_net = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size//2),
            nn.ReLU(),
            self.dropout2,
            nn.Linear(self.hidden_size//2, num_outputs)
        )
        
        # Add degrees of freedom network for Student-t distribution
        if self.distribution_type == "student_t":
            self.df_net = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size//2),
                nn.ReLU(),
                self.dropout2,
                nn.Linear(self.hidden_size//2, num_outputs)
            )

    def forward(self, x, attention_mask=None):
        # Generate padding mask from input if not provided
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = ~attention_mask  # Invert for MultiheadAttention
        
        # Pass sequence through LSTM
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout1(lstm_out)
        
        # Apply attention with padding mask
        attended_out, _ = self.attention(
            query=lstm_out,
            key=lstm_out,
            value=lstm_out,
            key_padding_mask=key_padding_mask
        )
        
        # Residual connection
        attended_out = lstm_out + attended_out
        
        # Calculate mean and std
        mean = self.mean_net(attended_out)
        std = F.softplus(self.std_net(attended_out)) + 1e-6
        
        # Apply fixed uncertainty budget if requested
        if self.fixed_uncertainty_budget:
            batch_size, seq_len, _ = std.shape
            time_weights = torch.arange(1, seq_len + 1, device=std.device).float() ** 0.5
            time_weights = time_weights.unsqueeze(0).unsqueeze(-1).expand_as(std)
            weighted_std = std * time_weights
            std_sum = weighted_std.sum(dim=(1, 2), keepdim=True)
            std = weighted_std / std_sum.clamp(min=1e-8)
        
        # For Student-t, also return degrees of freedom
        if self.distribution_type == "student_t":
            df = F.softplus(self.df_net(attended_out)) + 2.0  # df > 2 for finite variance
            return mean, std, df
        else:
            return mean, std

def _point_metrics(preds, targets, mask=None):
    """
    Calculate MAE and RMSE metrics only on valid (non-padded) values.
    Uses tensor slicing to completely avoid NaN math operations.
    
    Args:
        preds: Predictions
        targets: Target values
        mask: Binary mask (1 for valid values, 0 for padding)
        
    Returns:
        avg_mae, avg_rmse, final_pred_mae, final_pred_rmse
    """
    if mask is None:
        mask = create_padding_mask(targets)
    
    # Get indices of valid values
    valid_indices = mask.bool().nonzero(as_tuple=True)
    
    # Only use valid values
    valid_preds = preds[valid_indices]
    valid_targets = targets[valid_indices]
    
    # Calculate metrics directly on valid values
    abs_error = torch.abs(valid_preds - valid_targets)
    squared_error = (valid_preds - valid_targets).pow(2)
    
    # Calculate average metrics
    avg_mae = abs_error.mean()
    avg_rmse = torch.sqrt(squared_error.mean())
    
    # Calculate final prediction metrics
    try:
        # Get the final predictions for each sequence
        final_preds = preds[:, -1]
        final_targets = targets[:, -1]
        final_mask = mask[:, -1]
        
        # Get indices of valid final values
        final_valid_indices = final_mask.bool().nonzero(as_tuple=True)
        
        # Only use valid final values
        valid_final_preds = final_preds[final_valid_indices]
        valid_final_targets = final_targets[final_valid_indices]
        
        # Calculate metrics directly on valid final values
        final_abs_error = torch.abs(valid_final_preds - valid_final_targets)
        final_squared_error = (valid_final_preds - valid_final_targets).pow(2)
        
        final_pred_mae = final_abs_error.mean()
        final_pred_rmse = torch.sqrt(final_squared_error.mean())
    except:
        # If any issues occur with final prediction metrics, return zeros
        final_pred_mae = torch.tensor(0.0, device=preds.device)
        final_pred_rmse = torch.tensor(0.0, device=preds.device)

    return avg_mae.item(), avg_rmse.item(), final_pred_mae.item(), final_pred_rmse.item()

# def expand_labels(Y: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
#     """
#     Expands the labels tensor `Y` to match the target shape.

#     Args:
#         Y (torch.Tensor): The labels tensor of shape [B, D] or [B, T, D].
#         target (torch.Tensor): The target tensor to match shape with.

#     Returns:
#         torch.Tensor: Expanded labels tensor matching the target shape.
#     """
#     target_shape = target.shape  # Get the shape from the tensor
    
#     if Y.dim() == 2:  # If Y has shape [B, D]
#         seq_len = int(target_shape[1])  # Convert to Python int
#         Y = Y.unsqueeze(1)  # Add time dimension: [B, 1, D]
#         Y = Y.expand(-1, seq_len, -1)  # Expand to [B, seq_len, D]
#     elif Y.dim() == 3 and Y.size(1) == 1:  # If Y has shape [B, 1, D]
#         seq_len = int(target_shape[1])  # Convert to Python int
#         Y = Y.expand(-1, seq_len, -1)  # Expand to [B, seq_len, D]
#     elif Y.dim() == 3 and Y.size(1) != target_shape[1]:
#         # Y has shape [B, T', D] but T' != target_shape[1]
#         seq_len = int(target_shape[1])  # Convert to Python int
#         if Y.size(1) < seq_len:
#             # Expand if Y has fewer time steps
#             Y = Y.expand(-1, seq_len, -1)
#         else:
#             # Truncate if Y has more time steps
#             Y = Y[:, :seq_len, :]
            
#     return Y

def pad_tensors_to_max_length(tensor_list):
    """
    Pads a list of tensors to the same sequence length (dim=1) for concatenation.
    Handles both 2D and 3D tensors flexibly.
    
    Args:
        tensor_list: List of tensors with shape [batch_size, seq_len, feat_dim] or [batch_size, seq_len]
    
    Returns:
        List of padded tensors with matching sequence dimensions
    """
    if not tensor_list:
        return []
        
    # Find maximum sequence length across all tensors
    max_seq_len = max([tensor.size(1) for tensor in tensor_list])
    
    # Check if tensors are 2D or 3D
    is_3d = len(tensor_list[0].size()) == 3
    
    # Get feature dimension for 3D tensors, or default to 1 for 2D tensors
    feat_dim = tensor_list[0].size(2) if is_3d else 1
    
    # Create padded versions of all tensors
    padded_tensors = []
    
    for tensor in tensor_list:
        # Current dimensions
        curr_len = tensor.size(1)
        batch_size = tensor.size(0)
        
        # Ensure tensor is 3D by adding feature dimension if needed
        if len(tensor.size()) == 2:
            tensor = tensor.unsqueeze(-1)  # Convert [B, T] to [B, T, 1]
        
        # Create padded version if needed
        if curr_len < max_seq_len:
            padded = torch.zeros(batch_size, max_seq_len, tensor.size(2), device=tensor.device)
            padded[:, :curr_len, :] = tensor
            padded_tensors.append(padded)
        else:
            # Already at max length, no padding needed
            padded_tensors.append(tensor)
    
    return padded_tensors

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def plot_final_predictions(test_results, run_dir, num_samples=5, seed=42):
    """
    Plot test predictions vs ground truth with uncertainty bands.
    Updated to properly handle padded sequences using masks.
    
    Args:
        test_results: Dictionary containing test results (predictions, ground truth, uncertainty, masks)
        run_dir: Directory to save plots
        num_samples: Maximum number of samples to plot
        seed: Random seed for consistent sample selection
    
    Returns:
        Figure object
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    import random
    
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Check if we have test predictions
    if "test_predictions" not in test_results or test_results["test_predictions"] is None:
        print("No test predictions available to plot")
        return None
    
    # Get data
    predictions = test_results["test_predictions"]
    ground_truth = test_results["test_ground_truth"]
    uncertainty = test_results["test_uncertainty"]
    sample_ids = test_results["test_sample_ids"]
    masks = test_results.get("test_masks", None)
    
    # Determine how many samples to plot (min of available or requested)
    available_samples = len(sample_ids)
    num_to_plot = min(num_samples, available_samples)
    
    # Select random sample indices
    sample_indices = random.sample(range(available_samples), num_to_plot)
    
    # Create a figure with subplots for each sample
    fig, axes = plt.subplots(num_to_plot, 1, figsize=(12, 3*num_to_plot))
    if num_to_plot == 1:
        axes = [axes]  # Make axes iterable if only one subplot
    
    # Plot each sample
    for i, idx in enumerate(sample_indices):
        ax = axes[i]
        
        # Extract data for this sample
        time_steps = range(predictions.shape[1])
        pred = predictions[idx, :, 0].cpu().numpy()
        gt = ground_truth[idx, :, 0].cpu().numpy()
        uncert = uncertainty[idx, :, 0].cpu().numpy()
        
        # Use mask if available, otherwise filter by non-zero ground truth
        if masks is not None:
            valid_mask = masks[idx, :, 0].cpu().numpy() > 0.5
        else:
            valid_mask = ~np.isclose(gt, 0.0)
        
        # Check if we have any valid data
        if not np.any(valid_mask):
            ax.text(0.5, 0.5, f"No valid data for sample {sample_ids[idx]}", 
                    ha='center', va='center')
            continue
        
        # Extract valid data points using the mask
        valid_steps = np.array(time_steps)[valid_mask]
        valid_pred = pred[valid_mask]
        valid_gt = gt[valid_mask]
        valid_uncert = uncert[valid_mask]
        
        # Plot ground truth
        ax.plot(valid_steps, valid_gt, '-', color='#2ca02c', label='Ground Truth', 
            linewidth=2)
        
        # Plot prediction with error bars showing uncertainty
        ax.plot(valid_steps, valid_pred, 's-', color='#1f77b4', label='Prediction', 
                linewidth=1.5, markersize=4)
        
        # Add confidence intervals (shaded region)
        upper = valid_pred + valid_uncert
        lower = valid_pred - valid_uncert
        ax.fill_between(valid_steps, lower, upper, color='#1f77b4', alpha=0.2, 
                        label='Uncertainty (±1σ)')
        
        # Add labels and title
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Value')
        ax.set_title(f'Sample: {sample_ids[idx]}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Create directory if it doesn't exist
    os.makedirs(run_dir, exist_ok=True)
    
    # Save the figure
    plt.savefig(os.path.join(run_dir, "test_predictions.pdf"))
    
    return fig

def train_probabilistic_lstm(model, train_dataloader, val_dataloader=None, 
                        epochs=100, lr=1e-3, patience=15, transform_targets=False,
                        scheduler_type="cosine", min_lr=1e-5, lr_patience=5, 
                        lr_factor=0.5, lr_step_size=15, lr_gamma=0.1, 
                        lr_warmup_epochs=5, lr_pct_start=0.3,
                        loss_type="nll", distribution_type="gaussian",
                        nll_alpha=1.0, nll_beta=1.0, nll_gamma=1.0
                        ):
    """
    Trains a probabilistic LSTM model with uncertainty estimation.
    Now supports both Gaussian and Student-t distributions.
    
    Args:
        model: ProbabilisticLSTM instance
        train_dataloader: Training data loader
        val_dataloader: Validation data loader (optional)
        epochs: Number of training epochs
        lr: Initial learning rate
        patience: Early stopping patience
        transform_targets: Whether to log-transform targets
        scheduler_type: Type of learning rate scheduler
        min_lr: Minimum learning rate
        lr_patience: Epochs to wait before reducing LR on plateau
        lr_factor: Factor to reduce LR by on plateau
        lr_step_size: Epochs between LR steps for StepLR
        lr_gamma: Multiplier for StepLR
        lr_warmup_epochs: Warmup epochs for OneCycleLR
        lr_pct_start: Percentage of cycle spent increasing LR for OneCycleLR
        loss_type: Loss function to use ("nll", "mse", "mae")
        distribution_type: Type of distribution ("gaussian" or "student_t")
        nll_alpha: Weight for the constant term in NLL
        nll_beta: Weight for the uncertainty penalty term (log std)
        nll_gamma: Weight for the prediction error term
    
    Returns:
        Dictionary with training history
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Setup optimizer and early stopping (unchanged)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    early_stopper = EarlyStopping(patience=patience)
    
    # Set up learning rate scheduler
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )
    elif scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=lr_factor, patience=lr_patience, 
            min_lr=min_lr, verbose=True
        )
    elif scheduler_type == "one_cycle":
        steps_per_epoch = len(train_dataloader)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, total_steps=epochs * steps_per_epoch,
            pct_start=lr_pct_start, div_factor=25.0,
            final_div_factor=1e4,
            three_phase=False, verbose=False
        )
    elif scheduler_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=lr_step_size, gamma=lr_gamma
        )
    else:
        scheduler = None  # No scheduling
    
    # History dictionary to store metrics
    history = {k: [] for k in ["train_nll", "train_mae", "train_rmse", "val_nll", "val_mae", "val_rmse", 
                              "final_train_mae", "final_train_rmse", "final_val_mae", "final_val_rmse", 
                              "learning_rate", "train_mse", "val_mse"]}
    history["transform_targets"] = transform_targets
    history["loss_type"] = loss_type
    history["distribution_type"] = distribution_type
    
    # Training loop
    for epoch in tqdm(range(epochs), desc="Epochs"):
        model.train()
        train_nll = train_mae = train_rmse = train_mse = 0.0
        final_pred_maes = []
        final_pred_rmses = []
        
        for batch_sample_ids, X, Y, attention_mask in train_dataloader:
            X, Y, attention_mask = X.to(device), Y.to(device), attention_mask.to(device)
            
            # Preprocess data (mask creation, log transform)
            mask = attention_mask
            Y = Y.squeeze(-1)  # Remove last dimension
            
            if transform_targets:
                Y_orig = Y.clone()
                Y = torch.where(mask.bool(), torch.log1p(Y), Y)
            else:
                Y_orig = Y
                
            # Forward pass based on distribution type
            optimizer.zero_grad()
            
            if distribution_type == "student_t":
                mean, std, df = model(X, attention_mask=attention_mask)
                mean = mean.squeeze(-1)
                std = std.squeeze(-1)
                df = df.squeeze(-1)
            else:  # gaussian
                mean, std = model(X, attention_mask=attention_mask)
                mean = mean.squeeze(-1)
                std = std.squeeze(-1)
            
            # Calculate metrics on valid values
            valid_mean = mean[mask]
            valid_std = std[mask]
            valid_Y = Y[mask]
            
            if distribution_type == "student_t":
                valid_df = df[mask]
            
            # print(f"mask shape: {mask.shape}")
            
            # print(f"valid Y shape: {valid_Y.shape}")
            # print(f"valid Y\n{valid_Y}")
            
            # print(f"valid mean shape: {valid_mean.shape}")
            # print(f"valid mean\n{valid_mean}")
            
            nan_count_Y = torch.isnan(Y).sum().item()
            nan_count_mean = torch.isnan(mean).sum().item()
            nan_count_std = torch.isnan(std).sum().item()
            # print(f"NaN counts - Y: {nan_count_Y}, mean: {nan_count_mean}, std: {nan_count_std}")
            
            nan_count_valid_Y = torch.isnan(valid_Y).sum().item()
            nan_count_valid_mean = torch.isnan(valid_mean).sum().item()
            nan_count_valid_std = torch.isnan(valid_std).sum().item()
            # print(f"NaN counts (valid) - Y: {nan_count_valid_Y}, mean: {nan_count_valid_mean}, std: {nan_count_valid_std}")
            
            # check if there are any nan values in the mean, std, or Y
            if torch.isnan(valid_mean).any() or torch.isnan(valid_std).any() or torch.isnan(valid_Y).any():
                print("NaN values detected in valid mean, std, or Y. That is not good.")
            
            # Calculate loss based on selected loss type
            if loss_type == "nll":
                if distribution_type == "student_t":
                    loss = student_t_nll(mean, std, df, Y, mask, 
                        alpha=nll_alpha, 
                        beta=nll_beta, 
                        gamma=nll_gamma)
                else:  # gaussian
                    loss = gaussian_nll(mean, std, Y, mask, 
                        alpha=nll_alpha, 
                        beta=nll_beta, 
                        gamma=nll_gamma)
            elif loss_type == "mse":
                loss = (valid_mean - valid_Y).pow(2).mean()
            elif loss_type == "mae":
                loss = torch.abs(valid_mean - valid_Y).mean()
            
            # Backpropagation
            loss.backward()
            optimizer.step()
            
            # Track metrics
            if distribution_type == "student_t":
                train_nll += student_t_nll(mean, std, df, Y, mask).item()
            else:
                train_nll += gaussian_nll(mean, std, Y, mask).item()
            
            # Calculate point metrics
            with torch.no_grad():
                if transform_targets:
                    preds = torch.expm1(mean)
                    stds = std * (preds + 1)
                else:
                    preds = mean
                    stds = std
                    
                mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(preds, Y_orig, mask)
                train_mae += mae
                train_mse += (rmse ** 2)
                train_rmse += rmse
                final_pred_maes.append(final_pred_mae)
                final_pred_rmses.append(final_pred_rmse)
        
        # Calculate average metrics
        steps = len(train_dataloader)
        history["train_nll"].append(train_nll / steps)
        history["train_mse"].append(train_mse / steps)
        history["train_mae"].append(train_mae / steps)
        history["train_rmse"].append(train_rmse / steps)
        history["final_train_mae"].append(np.mean(final_pred_maes) if len(final_pred_maes) > 0 else 0)
        history["final_train_rmse"].append(np.mean(final_pred_rmses) if len(final_pred_rmses) > 0 else 0)
        
        # Store current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        history["learning_rate"].append(current_lr)
        
        # Validation loop
        if val_dataloader:
            model.eval()
            val_nll = val_mae = val_rmse = val_mse = 0.0
            final_val_maes = []
            final_val_rmses = []
            
            with torch.no_grad():
                for batch_val_ids, Xv, Yv, attention_mask_v in val_dataloader:
                    Xv, Yv, attention_mask_v = Xv.to(device), Yv.to(device), attention_mask_v.to(device)
                    
                    # Create mask for valid values
                    mask_v = attention_mask_v  # .float().unsqueeze(-1)  # Convert from [B,T] to [B,T,1]
                    
                    # Convert Y from [B, T, 1] to [B, T]
                    Yv = Yv.squeeze(-1)  # Remove last dimension
                    
                    # Apply log transformation if enabled
                    if transform_targets:
                        Yv_orig = Yv.clone()
                        # Only transform valid positions
                        Yv = torch.where(mask_v.bool(), torch.log1p(Yv), Yv)
                    else:
                        Yv_orig = Yv
                    
                    # Get predictions with uncertainty
                    # Forward pass with attention mask
                    if distribution_type == "student_t":
                        # Unpack 3 values for Student-t distribution
                        mean, std, df = model(Xv, attention_mask=attention_mask_v)
                        mean = mean.squeeze(-1)
                        std = std.squeeze(-1)
                        df = df.squeeze(-1)
                        
                        # Calculate NLL with Student-t distribution
                        val_nll += student_t_nll(mean, std, df, Yv, mask_v).item()
                    else:
                        # Unpack 2 values for Gaussian distribution
                        mean, std = model(Xv, attention_mask=attention_mask_v)
                        mean = mean.squeeze(-1)
                        std = std.squeeze(-1)
                        
                        # Calculate NLL with Gaussian distribution
                        val_nll += gaussian_nll(mean, std, Yv, mask_v).item()
                    
                    # Calculate metrics directly on valid values only
                    # valid_indices = mask.nonzero(as_tuple=True)
                    valid_mean = mean[mask_v]
                    valid_std = std[mask_v]
                    valid_Yv = Yv[mask_v]

                    # MSE on valid values only
                    # val_mse += ((valid_mean - valid_Yv).pow(2)).mean().item()

                    # # MAE on valid values only  
                    # val_mae += torch.abs(valid_mean - valid_Yv).mean().item()
                    
                    # Transform back to original scale if needed
                    if transform_targets:
                        preds = torch.expm1(mean)
                        # Scale uncertainty by derivative of expm1
                        stds = std * (preds + 1)
                    else:
                        preds = mean
                        stds = std
                        
                    # Calculate metrics with masking
                    mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(preds, Yv_orig, mask_v)
                    val_mae += mae
                    val_mse += (rmse ** 2)
                    val_rmse += rmse
                    final_val_maes.append(final_pred_mae)
                    final_val_rmses.append(final_pred_rmse)
            
            # Calculate average metrics
            val_steps = len(val_dataloader)
            val_nll_avg = val_nll / val_steps
            val_mse_avg = val_mse / val_steps
            val_mae_avg = val_mae / val_steps
            val_rmse_avg = val_rmse / val_steps
            final_val_mae_avg = np.mean(final_val_maes) if len(final_val_maes) > 0 else 0
            final_val_rmse_avg = np.mean(final_val_rmses) if len(final_val_rmses) > 0 else 0
            
            # Save validation metrics in history
            history["val_nll"].append(val_nll_avg)
            history["val_mse"].append(val_mse_avg)
            history["val_mae"].append(val_mae_avg)
            history["val_rmse"].append(val_rmse_avg)
            history["final_val_mae"].append(final_val_mae_avg)
            history["final_val_rmse"].append(final_val_rmse_avg)
            
            # Update learning rate scheduler if not OneCycleLR (which updates per batch)
            if scheduler_type == "plateau":
                # ReduceLROnPlateau needs validation metrics - use the selected loss
                if loss_type == "nll":
                    scheduler.step(val_nll_avg)
                elif loss_type == "mse":
                    scheduler.step(val_mse_avg)
                elif loss_type == "mae":
                    scheduler.step(val_mae_avg)
            elif scheduler_type in ["cosine", "step"] and scheduler is not None:
                scheduler.step()
            
            # Print epoch summary with current learning rate
            if loss_type == "nll":
                primary_loss = val_nll_avg
                # Include distribution type for NLL loss
                loss_display = f"{loss_type} ({distribution_type})"
            elif loss_type == "mse":
                primary_loss = val_mse_avg
                loss_display = loss_type
            elif loss_type == "mae":
                primary_loss = val_mae_avg
                loss_display = loss_type
            else:
                # Default fallback if unknown loss type
                primary_loss = val_mae_avg
                loss_display = loss_type

            print(f"Ep {epoch+1}/{epochs} | LR {current_lr:.6f} | Loss ({loss_display}) {primary_loss:.3f} | "
                f"Train NLL {history['train_nll'][-1]:.3f} | Train MSE {history['train_mse'][-1]:.3f} | "
                f"Train MAE {history['train_mae'][-1]:.3f} | Train RMSE {history['train_rmse'][-1]:.3f} | "
                f"Final Train MAE {history['final_train_mae'][-1]:.3f} | "
                f"Val NLL {val_nll_avg:.3f} | Val MSE {val_mse_avg:.3f} | "
                f"Val MAE {val_mae_avg:.3f} | Val RMSE {val_rmse_avg:.3f} | "
                f"Final Val MAE {final_val_mae_avg:.3f}")
            
            # Create a metrics dictionary for early stopping
            current_metrics = {
                "epoch": epoch,
                "val_nll": val_nll_avg,
                "val_mse": val_mse_avg,
                "val_mae": val_mae_avg,
                "val_rmse": val_rmse_avg,
                "final_val_mae": final_val_mae_avg,
                "final_val_rmse": final_val_rmse_avg,
                "train_nll": history["train_nll"][-1],
                "train_mse": history["train_mse"][-1],
                "train_mae": history["train_mae"][-1],
                "train_rmse": history["train_rmse"][-1],
                "final_train_mae": history["final_train_mae"][-1],
                "final_train_rmse": history["final_train_rmse"][-1],
                "learning_rate": current_lr
            }
            
            # Use the appropriate validation metric for early stopping
            # if loss_type == "nll":
            #     early_stop_metric = val_nll_avg
            # elif loss_type == "mse":
            #     early_stop_metric = val_mse_avg
            # elif loss_type == "mae":
            #     early_stop_metric = val_mae_avg
            # else:
            #     early_stop_metric = val_mae_avg  # Default to MAE if unknown loss type
            
            # Use the selected loss type for early stopping
            early_stop_metric = val_mae_avg
            
            # Early stopping with all metrics
            early_stopper.step(early_stop_metric, model, metrics=current_metrics)
            if early_stopper.early_stop:
                print(f"Early stopping triggered at epoch {epoch} based on {loss_type.upper()}.")
                break
        else:
            # Update learning rate scheduler if not OneCycleLR and no validation data
            if scheduler_type in ["cosine", "step"] and scheduler is not None:
                scheduler.step()
                
            print(f"Ep {epoch+1}/{epochs} | LR {current_lr:.6f} | Loss ({loss_type}) {history[f'train_{loss_type}'][-1]:.3f} | "
                  f"Train NLL {history['train_nll'][-1]:.3f} | Train MSE {history['train_mse'][-1]:.3f} | "
                  f"Train MAE {history['train_mae'][-1]:.3f} | Train RMSE {history['train_rmse'][-1]:.3f} | "
                  f"Final Train MAE {history['final_train_mae'][-1]:.3f}")
                  
    # Restore best weights
    early_stopper.restore_best_weights(model)
    
    # Add the best metrics to history
    best_metrics = early_stopper.get_best_metrics()
    if best_metrics:
        history["best_metrics"] = best_metrics
        # Log the best metrics
        print("\nBest model metrics (epoch {}):".format(best_metrics.get("epoch", "N/A")))
        print(f"Val NLL: {best_metrics.get('val_nll', 'N/A'):.4f} | "
              f"Val MSE: {best_metrics.get('val_mse', 'N/A'):.4f} | "
              f"Val MAE: {best_metrics.get('val_mae', 'N/A'):.4f} | "
              f"Val RMSE: {best_metrics.get('val_rmse', 'N/A'):.4f} | "
              f"Final Val MAE: {best_metrics.get('final_val_mae', 'N/A'):.4f}")
    
    return history

def evaluate_probabilistic_lstm(model, test_dataloader, transform_targets=False, distribution_type="gaussian"):
    """
    Evaluates a probabilistic LSTM model on test data.
    Supports both Gaussian and Student-t distributions.
    
    Args:
        model: Trained ProbabilisticLSTM model
        test_dataloader: Test data loader
        transform_targets: Whether targets were log-transformed during training
        distribution_type: Type of distribution ("gaussian" or "student_t")
    
    Returns:
        Dictionary with test metrics and predictions
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # Metrics storage
    test_nll = test_mae = test_rmse = test_mse = 0.0
    final_pred_test_maes = []
    final_pred_test_rmses = []
    
    # For collecting test predictions
    test_predictions = []
    test_ground_truth = []
    test_uncertainty = []
    test_sample_ids = []
    test_masks = []
    test_dfs = [] if distribution_type == "student_t" else None
    
    with torch.no_grad():
        for batch_test_ids, X, Y, attention_masks in test_dataloader:
            X, Y, attention_masks = X.to(device), Y.to(device), attention_masks.to(device)

            # Remove last dimension [B, T, 1] to [B, T]
            Y = Y.squeeze(-1)

            # Create mask for valid values
            mask = attention_masks
            
            # Apply log transformation if needed
            if transform_targets:
                Y_orig = Y.clone()
                # Only transform valid positions
                Y = torch.where(mask.bool(), torch.log1p(Y), Y)
            else:
                Y_orig = Y
            
            # Get predictions with uncertainty based on distribution type
            if distribution_type == "student_t":
                # Unpack 3 values for Student-t distribution
                mean, std, df = model(X, attention_mask=attention_masks)
                mean = mean.squeeze(-1)
                std = std.squeeze(-1)
                df = df.squeeze(-1)
                
                # Calculate NLL with Student-t distribution
                test_loss = student_t_nll(mean, std, df, Y, mask)
            else:
                # Unpack 2 values for Gaussian distribution
                mean, std = model(X, attention_mask=attention_masks)
                mean = mean.squeeze(-1)
                std = std.squeeze(-1)
                
                # Calculate NLL with Gaussian distribution
                test_loss = gaussian_nll(mean, std, Y, mask)
            
            test_nll += test_loss.item()
            
            # Transform back to original scale if needed
            if transform_targets:
                preds = torch.expm1(mean)
                # Scale uncertainty by derivative of expm1
                stds = std * (preds + 1)
            else:
                preds = mean
                stds = std
            
            # Calculate metrics with masking
            mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(preds, Y_orig, mask)
            test_mae += mae
            test_rmse += rmse
            final_pred_test_maes.append(final_pred_mae)
            final_pred_test_rmses.append(final_pred_rmse)
            
            # Store predictions, ground truth, uncertainty, and masks
            test_predictions.append(preds.detach().cpu())
            test_ground_truth.append(Y_orig.detach().cpu())
            test_uncertainty.append(stds.detach().cpu())
            test_masks.append(mask.detach().cpu())
            test_sample_ids.extend(batch_test_ids)
            
            # Store degrees of freedom if using Student-t
            if distribution_type == "student_t":
                test_dfs.append(df.detach().cpu())
    
    # Calculate average metrics
    steps = len(test_dataloader)
    avg_nll = test_nll / steps
    avg_mse = test_mse / steps
    avg_mae = test_mae / steps
    avg_rmse = test_rmse / steps
    
    final_mae = np.mean(final_pred_test_maes) if final_pred_test_maes else 0
    final_rmse = np.mean(final_pred_test_rmses) if final_pred_test_rmses else 0
    
    # Pad tensors to the same sequence length before concatenation
    if test_predictions:
        padded_predictions = pad_tensors_to_max_length(test_predictions)
        padded_ground_truth = pad_tensors_to_max_length(test_ground_truth)
        padded_uncertainty = pad_tensors_to_max_length(test_uncertainty)
        padded_masks = pad_tensors_to_max_length(test_masks)
        
        # Concatenate padded tensors
        concatenated_predictions = torch.cat(padded_predictions, dim=0)
        concatenated_ground_truth = torch.cat(padded_ground_truth, dim=0)
        concatenated_uncertainty = torch.cat(padded_uncertainty, dim=0)
        concatenated_masks = torch.cat(padded_masks, dim=0)
        
        # Process degrees of freedom if Student-t
        if distribution_type == "student_t" and test_dfs:
            padded_dfs = pad_tensors_to_max_length(test_dfs)
            concatenated_dfs = torch.cat(padded_dfs, dim=0)
        else:
            concatenated_dfs = None
    else:
        concatenated_predictions = None
        concatenated_ground_truth = None
        concatenated_uncertainty = None
        concatenated_masks = None
        concatenated_dfs = None
    
    # Prepare results
    results = {
        "test_nll": avg_nll,
        "test_mse": avg_mse,
        "test_mae": avg_mae,
        "test_rmse": avg_rmse,
        "final_test_mae": final_mae,
        "final_test_rmse": final_rmse,
        "test_predictions": concatenated_predictions,
        "test_ground_truth": concatenated_ground_truth,
        "test_uncertainty": concatenated_uncertainty,
        "test_masks": concatenated_masks,
        "test_sample_ids": test_sample_ids
    }
    
    # Add degrees of freedom if Student-t
    if distribution_type == "student_t":
        results["test_dfs"] = concatenated_dfs
    
    print(f"Test evaluation: NLL {avg_nll:.4f} | MSE {avg_mse:.4f} | MAE {avg_mae:.4f} | "
          f"RMSE {avg_rmse:.4f} | Final MAE {final_mae:.4f} | Final RMSE {final_rmse:.4f}")
    
    return results

if __name__ == "__main__":
    import os
    from datetime import datetime
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch
    import json
    from preprocessing.SequenceTextualEDAICDataset import get_sequence_dataloader
    from utils.config import BayesianLSTMConfig
    from torchinfo import summary
    
    # Import and set up config
    cfg = BayesianLSTMConfig()
    print(f"Probabilistic LSTM config:\n{cfg}")
       
    # Set random seed for reproducibility
    set_seed(seed=cfg.seed)
    print(f"Random seed set to {cfg.seed}")

    # Get data loaders
    train_dl = get_sequence_dataloader(
        batch_size=cfg.batch_size, 
        split="train", 
        shuffle=cfg.shuffle, 
        dataset_dir=cfg.dataset_dir, 
        label_file_path=cfg.label_file, 
        model_name=cfg.model_name, 
        model_type=cfg.model_type, 
        sum_labels=cfg.sum_labels, 
        label_per_utterance=cfg.label_per_utterance
    )
    
    val_dl = get_sequence_dataloader(
        batch_size=cfg.batch_size, 
        split="dev", 
        shuffle=cfg.shuffle, 
        dataset_dir=cfg.dataset_dir, 
        label_file_path=cfg.label_file, 
        model_name=cfg.model_name, 
        model_type=cfg.model_type, 
        sum_labels=cfg.sum_labels, 
        label_per_utterance=cfg.label_per_utterance
    )
    
    test_dl = get_sequence_dataloader(
        batch_size=cfg.batch_size, 
        split="test", 
        shuffle=cfg.shuffle, 
        dataset_dir=cfg.dataset_dir, 
        label_file_path=cfg.label_file, 
        model_name=cfg.model_name, 
        model_type=cfg.model_type, 
        sum_labels=cfg.sum_labels, 
        label_per_utterance=cfg.label_per_utterance
    )
    
    # Get embedding dimension from data
    embed_dim = next(iter(train_dl))[1].size(2)
    seq_len = next(iter(train_dl))[1].size(1)
    
    # Create model - using standard PyTorch LSTM
    model = ProbabilisticLSTMSeq2Seq(
        embed_dim=embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        bidirectional=cfg.bidirectional,
        num_outputs=cfg.label_dim,
        dropout=cfg.dropout,
        fixed_uncertainty_budget=cfg.fixed_uncertainty_budget,
        distribution_type=cfg.distribution_type  # Pass the distribution type
    )
    
    print(summary(model, input_size=(cfg.batch_size, seq_len, embed_dim)))
    
    # Train the model - using direct Gaussian NLL optimization
    history = train_probabilistic_lstm(
        model=model,
        train_dataloader=train_dl,
        val_dataloader=val_dl,
        epochs=cfg.num_epochs,
        lr=cfg.learning_rate,
        patience=cfg.early_stopping_patience,
        transform_targets=cfg.transform_targets,
        scheduler_type=cfg.lr_scheduler,
        min_lr=cfg.min_lr,
        lr_patience=cfg.lr_patience,
        lr_factor=cfg.lr_factor,
        lr_step_size=cfg.lr_step_size,
        lr_gamma=cfg.lr_gamma,
        lr_warmup_epochs=cfg.lr_warmup_epochs,
        lr_pct_start=cfg.lr_pct_start,
        loss_type=cfg.loss_type,
        distribution_type=cfg.distribution_type,
        nll_alpha=cfg.nll_alpha,
        nll_beta=cfg.nll_beta,
        nll_gamma=cfg.nll_gamma
    )
    
    # Save model and metrics
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("training_runs", f"prob_lstm_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(run_dir, "prob_lstm.pth"))
    
    # Filter out non-metric attributes before saving to CSV
    metric_keys = [key for key in history.keys() if not isinstance(history[key], torch.Tensor) 
                  and isinstance(history[key], (list, np.ndarray))]
    metrics_df = pd.DataFrame({key: history[key] for key in metric_keys})
    metrics_df.to_csv(os.path.join(run_dir, "metrics.csv"), index=False)
    print(f"Saved run → {run_dir}")
    
    # Save the config
    config_dict = cfg.to_dict()
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=4)
    print(f"Saved config to {os.path.join(run_dir, 'config.json')}")
    
    # Evaluate on test set
    print("\nEvaluating model on test set...")
    test_results = evaluate_probabilistic_lstm(
        model=model,
        test_dataloader=test_dl,
        transform_targets=cfg.transform_targets,
        distribution_type=cfg.distribution_type  # Add this parameter
    )
    
    # Save test metrics
    test_metrics = {
        "test_nll": test_results["test_nll"],
        "test_mae": test_results["test_mae"],
        "test_rmse": test_results["test_rmse"],
        "final_test_mae": test_results["final_test_mae"],
        "final_test_rmse": test_results["final_test_rmse"]
    }
    test_df = pd.DataFrame([test_metrics])
    test_df.to_csv(os.path.join(run_dir, "test_metrics.csv"), index=False)
    
    # Save test predictions
    if "test_predictions" in test_results:
        # Create predictions directory
        pred_dir = os.path.join(run_dir, 'predictions')
        os.makedirs(pred_dir, exist_ok=True)
        
        # Save to CSV
        records = []
        for i, participant_id in enumerate(test_results["test_sample_ids"]):
            # For each timestep
            for t in range(test_results["test_predictions"].shape[1]):
                records.append({
                    'participant_id': participant_id,
                    'timestep': t,
                    'prediction': test_results["test_predictions"][i, t, 0].item(),
                    'ground_truth': test_results["test_ground_truth"][i, t, 0].item(),
                    'uncertainty': test_results["test_uncertainty"][i, t, 0].item(),
                    'source': 'test'
                })
        
        # Create DataFrame and save to CSV
        pred_df = pd.DataFrame(records)
        csv_file = os.path.join(pred_dir, 'predictions_test.csv')
        pred_df.to_csv(csv_file, index=False)
        print(f"Saved test predictions to {csv_file}")
        
        # Plot sample predictions with uncertainty
        plot_final_predictions(test_results, run_dir, num_samples=5)
        print(f"Saved prediction plots to {os.path.join(run_dir, 'test_predictions.pdf')}")
    
    # Plot metrics
    train_color = '#1f77b4'  # Dark blue
    val_color = '#ff7f0e'    # Dark orange
    
    # Create a figure for train/val metrics over epochs
    plt.figure(figsize=(18, 6))
    axes = plt.subplots(1, 3, figsize=(18, 6))[1]

    # Plot NLL
    axes[0].plot(history["train_nll"], label="Train NLL", marker='o', color=train_color, markersize=4)
    if "val_nll" in history and history["val_nll"]:
        axes[0].plot(history["val_nll"], label="Validation NLL", marker='s', color=val_color, markersize=4)
    axes[0].set_title("Negative Log Likelihood (NLL)")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("NLL")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot RMSE
    axes[1].plot(history["train_rmse"], label="Train RMSE", marker='o', color=train_color, markersize=4)
    if "val_rmse" in history and history["val_rmse"]:
        axes[1].plot(history["val_rmse"], label="Validation RMSE", marker='s', color=val_color, markersize=4)
    axes[1].set_title("Root Mean Squared Error (RMSE)")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("RMSE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Plot MAE
    axes[2].plot(history["train_mae"], label="Train MAE", marker='o', color=train_color, markersize=4)
    if "val_mae" in history and history["val_mae"]:
        axes[2].plot(history["val_mae"], label="Validation MAE", marker='s', color=val_color, markersize=4)
    axes[2].set_title("Mean Absolute Error (MAE)")
    axes[2].set_xlabel("Epochs")
    axes[2].set_ylabel("MAE")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "train_val_metrics.pdf"))
    
    # Plot final prediction metrics
    plt.figure(figsize=(12, 6))
    axes = plt.subplots(1, 2, figsize=(12, 6))[1]

    # Plot Final MAE
    axes[0].plot(history["final_train_mae"], label="Final Train MAE", marker='o', color=train_color, markersize=4)
    if "final_val_mae" in history and history["final_val_mae"]:
        axes[0].plot(history["final_val_mae"], label="Final Validation MAE", marker='s', color=val_color, markersize=4)
    axes[0].set_title("Final Prediction Mean Absolute Error (MAE)")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("MAE")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot Final RMSE
    axes[1].plot(history["final_train_rmse"], label="Final Train RMSE", marker='o', color=train_color, markersize=4)
    if "final_val_rmse" in history and history["final_val_rmse"]:
        axes[1].plot(history["final_val_rmse"], label="Final Validation RMSE", marker='s', color=val_color, markersize=4)
    axes[1].set_title("Final Prediction Root Mean Squared Error (RMSE)")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("RMSE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "final_metrics.pdf"))
    
    # After other plots in the main method, add this code
    if "learning_rate" in history:
        plt.figure(figsize=(10, 5))
        plt.plot(history["learning_rate"], marker='o', markersize=4, linestyle='-', color='#2ca02c')
        plt.title("Learning Rate Schedule")
        plt.xlabel("Epochs")
        plt.ylabel("Learning Rate")
        plt.grid(True, alpha=0.3)
        plt.yscale('log')  # Log scale for better visualization
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "learning_rate_schedule.pdf"))
    
    # Plot uncertainty vs error correlation
    if "test_predictions" in test_results:
        plt.figure(figsize=(10, 6))

        # Extract predictions, ground truth and uncertainty
        predictions = test_results["test_predictions"].view(-1)
        ground_truth = test_results["test_ground_truth"].view(-1)
        uncertainty = test_results["test_uncertainty"].view(-1)

        # Calculate error
        error = torch.abs(predictions - ground_truth).cpu().numpy()
        uncertainty_values = uncertainty.cpu().numpy()

        # Plot scatter with hexbin for density visualization
        plt.hexbin(uncertainty_values, error, gridsize=30, cmap='Blues', mincnt=1)
        plt.colorbar(label="Count")
        
        # Add correlation coefficient
        corr = np.corrcoef(uncertainty_values, error)[0, 1]
        plt.title(f"Uncertainty vs Error (Correlation: {corr:.3f})")
        plt.xlabel("Predicted Uncertainty (std)")
        plt.ylabel("Absolute Error")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "uncertainty_vs_error.pdf"))
        
    print(f"\nTest metrics: NLL={test_results['test_nll']:.4f}, MAE={test_results['test_mae']:.4f}, "
          f"RMSE={test_results['test_rmse']:.4f}, Final MAE={test_results['final_test_mae']:.4f}, "
          f"Final RMSE={test_results['final_test_rmse']:.4f}")
    
    print("\nTraining and evaluation complete!")