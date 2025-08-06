import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import copy
from datetime import datetime
from tqdm import tqdm
import random
import matplotlib.pyplot as plt
import pandas as pd
import json

# from models.pttsd_model import (
#     ProbabilisticTemporalTransformerSeq2Seq, 
#     improved_probabilistic_loss,
#     TemporalUncertaintyRegularization,
#     evidential_regression_loss,
#     improved_evidential_loss
# )
from models.pttsd import (
    ProbabilisticLSTM,
    evidential_regression_loss
)
from utils.pttsd_config import ImprovedBayesianLSTMConfig
from utils.early_stopping import EarlyStopping
from utils.distributions import (
    gaussian_nll, student_t_nll, create_padding_mask,
    GaussianDistribution, StudentTDistribution
)
from utils.visualization import (
    pad_tensors_to_max_length,
    plot_predictions_with_uncertainty, 
    collect_predictions_during_training,
    analyze_evidential_uncertainty,
    analyze_uncertainty_calibration,
    plot_uncertainty_vs_error_correlation,
    plot_training_metrics,
    plot_final_prediction_metrics,
    plot_learning_rate_schedule
)
from preprocessing.SequenceTextualEDAICDataset import get_sequence_dataloader
from torchinfo import summary


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def _point_metrics(preds, targets, mask=None, seq2seq=True):
    """
    Calculate MAE and RMSE metrics only on valid (non-padded) values.
    Uses tensor slicing to completely avoid NaN math operations.
    
    Args:
        preds: Predictions
        targets: Target values
        mask: Binary mask (1 for valid values, 0 for padding)
        seq2seq: If False, only calculate metrics for final predictions
        
    Returns:
        avg_mae, avg_rmse, final_pred_mae, final_pred_rmse
    """
    if mask is None:
        mask = create_padding_mask(targets)
    
    if not seq2seq:
        # For seq2one mode, predictions are already final predictions
        # preds shape: [batch_size, 1, num_outputs]
        # targets shape should be participant-level labels
        preds_flat = preds.squeeze()  # [batch_size] or [batch_size, num_outputs]
        if targets.dim() > 1:
            targets_flat = targets[:, -1] if targets.shape[1] > 1 else targets.squeeze()
        else:
            targets_flat = targets
        
        abs_error = torch.abs(preds_flat - targets_flat)
        squared_error = (preds_flat - targets_flat).pow(2)
        
        avg_mae = abs_error.mean()
        avg_rmse = torch.sqrt(squared_error.mean())
        final_pred_mae = avg_mae  # Same as average for seq2one
        final_pred_rmse = avg_rmse
        
        return avg_mae.item(), avg_rmse.item(), final_pred_mae.item(), final_pred_rmse.item()
    
    # Original seq2seq logic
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


def train_pttsd(model, train_dataloader, val_dataloader=None, 
                epochs=100, lr=1e-3, patience=15, transform_targets=False,
                scheduler_type="cosine", min_lr=1e-5, lr_patience=5, 
                lr_factor=0.5, lr_step_size=15, lr_gamma=0.1, 
                lr_warmup_epochs=5, lr_pct_start=0.3,
                loss_type="nll", distribution_type="gaussian",
                nll_alpha=1.0, nll_beta=1.0, nll_gamma=1.0,
                use_uncertainty_regularization=True,
                temporal_smooth_weight=0.005,
                diversity_weight=0.005,
                calibration_weight=0.05,
                seq2seq=True):  # NEW parameter
    """
    Trains a Probabilistic Temporal Transformer Sequence-to-Sequence model with uncertainty estimation.
    
    Args:
        model: ProbabilisticTemporalTransformerSeq2Seq instance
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
        use_uncertainty_regularization: Whether to use improved loss with regularization
        temporal_smooth_weight: Weight for temporal smoothness regularization
        diversity_weight: Weight for uncertainty diversity regularization
        calibration_weight: Weight for calibration regularization
        seq2seq: Whether to use sequence-to-sequence (True) or sequence-to-one (False) mode
    
    Returns:
        Dictionary with training history
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Setup optimizer and early stopping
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
    history["seq2seq"] = seq2seq  # NEW: Store seq2seq mode in history
    
    # Training loop
    for epoch in tqdm(range(epochs), desc="Epochs"):
        model.train()
        train_nll = train_mae = train_rmse = train_mse = 0.0
        final_pred_maes = []
        final_pred_rmses = []
        
        for batch_sample_ids, X, Y, attention_mask, raw_utterances in train_dataloader:
            X, Y, attention_mask = X.to(device), Y.to(device), attention_mask.to(device)
            
            # Preprocess data (mask creation, log transform)
            mask = attention_mask
            Y = Y.squeeze(-1)  # Remove last dimension: [10, 1, 1] -> [10, 1]
            
            # Handle mask and targets based on seq2seq mode
            if not seq2seq:
                # For seq2one mode, create a simple mask that matches Y dimensions
                mask = torch.ones(Y.shape[0], Y.shape[1], device=Y.device, dtype=attention_mask.dtype)
            else:
                # For seq2seq mode, use the full attention mask
                mask = attention_mask
            
            # Apply log transformation
            if transform_targets:
                Y_orig = Y.clone()
                Y = torch.where(mask.bool(), torch.log1p(Y), Y)
            else:
                Y_orig = Y
                
            # Forward pass based on distribution type
            optimizer.zero_grad()
            
            if distribution_type == "evidential":
                # Evidential returns 3 values: mean, uncertainty, (gamma, alpha, beta)
                mean, std, evidential_params = model(X, attention_mask=attention_mask)
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                std = std.squeeze(-1) if std.shape[-1] == 1 else std
                gamma, alpha, beta = evidential_params
            elif distribution_type == "student_t":
                mean, std, df = model(X, attention_mask=attention_mask)
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                std = std.squeeze(-1) if std.shape[-1] == 1 else std
                df = df.squeeze(-1) if df.shape[-1] == 1 else df
            else:  # gaussian
                output = model(X, attention_mask=attention_mask)
                if len(output) == 2:
                    mean, std = output
                elif len(output) == 3:
                    mean, std, _ = output  # Handle case where model returns 3 values
                else:
                    raise ValueError(f"Unexpected number of outputs from model: {len(output)}")
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                # Fix: Check if std is None before trying to squeeze
                if std is not None:
                    std = std.squeeze(-1) if std.shape[-1] == 1 else std

            # Calculate loss based on selected loss type and mode
            if distribution_type == "evidential":
                # Pass the full tensors (before masking) to the improved loss
                loss = evidential_regression_loss(
                    y_true=Y,  # Ground truth values
                    gamma=gamma.squeeze(-1) if len(gamma.shape) == 3 else gamma,
                    alpha=alpha.squeeze(-1) if len(alpha.shape) == 3 else alpha,
                    beta=beta.squeeze(-1) if len(beta.shape) == 3 else beta,
                    mu=mean,  # Mean predictions
                    mask=mask,  # Pass the mask for proper handling
                    lambda_reg=0.01,
                    temporal_smooth_weight=temporal_smooth_weight if seq2seq else 0.0,  # No temporal smoothing for seq2one
                    diversity_weight=diversity_weight,
                    calibration_weight=calibration_weight
                )
            elif loss_type == "nll":
                # Fix: Check if std is None before using NLL loss
                if std is None:
                    # For deterministic models, fall back to MSE loss
                    if seq2seq:
                        valid_indices = mask.bool().nonzero(as_tuple=True)
                        valid_mean = mean[valid_indices]
                        valid_Y = Y[valid_indices]
                    else:
                        valid_mean = mean.squeeze()
                        valid_Y = Y.squeeze()
                    loss = (valid_mean - valid_Y).pow(2).mean()
                else:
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
                if seq2seq:
                    valid_indices = mask.bool().nonzero(as_tuple=True)
                    valid_mean = mean[valid_indices]
                    valid_Y = Y[valid_indices]
                else:
                    valid_mean = mean.squeeze()
                    valid_Y = Y.squeeze()
                loss = (valid_mean - valid_Y).pow(2).mean()
            elif loss_type == "mae":
                if seq2seq:
                    valid_indices = mask.bool().nonzero(as_tuple=True)
                    valid_mean = mean[valid_indices]
                    valid_Y = Y[valid_indices]
                else:
                    valid_mean = mean.squeeze()
                    valid_Y = Y.squeeze()
                loss = torch.abs(valid_mean - valid_Y).mean()
            
            # Backpropagation
            loss.backward()
            optimizer.step()
            
            # Prevent gradient explosion which results in NaNs in the model forward pass
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Track metrics
            if distribution_type == "evidential":
                # For evidential, we need to calculate NLL using the evidential loss
                train_nll += evidential_regression_loss(
                    y_true=Y,
                    gamma=gamma.squeeze(-1) if len(gamma.shape) == 3 else gamma,
                    alpha=alpha.squeeze(-1) if len(alpha.shape) == 3 else alpha,
                    beta=beta.squeeze(-1) if len(beta.shape) == 3 else beta,
                    mu=mean,
                    mask=mask,
                    lambda_reg=0.01
                ).item()
            elif std is not None:  # Fix: Only calculate NLL if std exists
                if distribution_type == "student_t":
                    train_nll += student_t_nll(mean, std, df, Y, mask).item()
                else:
                    train_nll += gaussian_nll(mean, std, Y, mask).item()
            else:
                # For deterministic models, use MSE as a proxy for NLL
                if seq2seq:
                    valid_indices = mask.bool().nonzero(as_tuple=True)
                    valid_mean = mean[valid_indices]
                    valid_Y = Y[valid_indices]
                else:
                    valid_mean = mean.squeeze()
                    valid_Y = Y.squeeze()
                train_nll += (valid_mean - valid_Y).pow(2).mean().item()
            
            # Calculate point metrics
            with torch.no_grad():
                if transform_targets:
                    preds = torch.expm1(mean)
                    # Fix: Only calculate stds if std is not None
                    stds = std * (preds + 1) if std is not None else None
                else:
                    preds = mean
                    stds = std
                        
                # For _point_metrics, use the full tensors with mask
                mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(
                    torch.expm1(mean) if transform_targets else mean,
                    Y_orig,
                    mask,
                    seq2seq=seq2seq
                )
                    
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
        
        # Validation loop (similar modifications needed)
        if val_dataloader:
            model.eval()
            val_nll = val_mae = val_rmse = val_mse = 0.0
            final_val_maes = []
            final_val_rmses = []
            
            with torch.no_grad():
                for batch_val_ids, Xv, Yv, attention_mask_v, raw_utterances_v in val_dataloader:
                    Xv, Yv, attention_mask_v = Xv.to(device), Yv.to(device), attention_mask_v.to(device)
                    
                    # Create mask for valid values
                    mask_v = attention_mask_v
                    
                    # Convert Y from [B, T, 1] to [B, T]
                    Yv = Yv.squeeze(-1)  # Remove last dimension
                    
                    # Handle mask based on seq2seq mode
                    if not seq2seq:
                        # For seq2one mode, create a simple mask that matches Yv dimensions
                        mask_v = torch.ones(Yv.shape[0], Yv.shape[1], device=Yv.device, dtype=attention_mask_v.dtype)
                    else:
                        # For seq2seq mode, use the full attention mask
                        mask_v = attention_mask_v
                    
                    # Apply log transformation if enabled
                    if transform_targets:
                        Yv_orig = Yv.clone()
                        Yv = torch.where(mask_v.bool(), torch.log1p(Yv), Yv)
                    else:
                        Yv_orig = Yv
                    
                    # Get predictions with uncertainty (same as training forward pass logic)
                    if distribution_type == "evidential":
                        mean, std, evidential_params = model(Xv, attention_mask=attention_mask_v)
                        mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                        std = std.squeeze(-1) if std.shape[-1] == 1 else std
                        gamma, alpha, beta = evidential_params
                        
                        val_nll += evidential_regression_loss(
                            y_true=Yv,
                            gamma=gamma.squeeze(-1) if len(gamma.shape) == 3 else gamma,
                            alpha=alpha.squeeze(-1) if len(alpha.shape) == 3 else alpha,
                            beta=beta.squeeze(-1) if len(beta.shape) == 3 else beta,
                            mu=mean,
                            mask=mask_v,
                            lambda_reg=0.01
                        ).item()
                    elif distribution_type == "student_t":
                        mean, std, df = model(Xv, attention_mask=attention_mask_v)
                        mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                        # Fix: Check if std is None
                        if std is not None:
                            std = std.squeeze(-1) if std.shape[-1] == 1 else std
                            df = df.squeeze(-1) if df.shape[-1] == 1 else df
                            val_nll += student_t_nll(mean, std, df, Yv, mask_v).item()
                        else:
                            # For deterministic models, use MSE as proxy
                            if seq2seq:
                                valid_indices = mask_v.bool().nonzero(as_tuple=True)
                                valid_mean = mean[valid_indices]
                                valid_Yv = Yv[valid_indices]
                            else:
                                valid_mean = mean.squeeze()
                                valid_Yv = Yv.squeeze()
                            val_nll += (valid_mean - valid_Yv).pow(2).mean().item()
                    else:  # gaussian
                        output = model(Xv, attention_mask=attention_mask_v)
                        if len(output) == 2:
                            mean, std = output
                        elif len(output) == 3:
                            mean, std, _ = output
                        else:
                            raise ValueError(f"Unexpected number of outputs from model: {len(output)}")
                        mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                        # Fix: Check if std is None
                        if std is not None:
                            std = std.squeeze(-1) if std.shape[-1] == 1 else std
                            val_nll += gaussian_nll(mean, std, Yv, mask_v).item()
                        else:
                            # For deterministic models, use MSE as proxy
                            if seq2seq:
                                valid_indices = mask_v.bool().nonzero(as_tuple=True)
                                valid_mean = mean[valid_indices]
                                valid_Yv = Yv[valid_indices]
                            else:
                                valid_mean = mean.squeeze()
                                valid_Yv = Yv.squeeze()
                            val_nll += (valid_mean - valid_Yv).pow(2).mean().item()
                    
                    # Transform back to original scale if needed
                    if transform_targets:
                        preds = torch.expm1(mean)
                        # Fix: Only calculate stds if std is not None
                        stds = std * (preds + 1) if std is not None else None
                    else:
                        preds = mean
                        stds = std
                        
                    # Calculate metrics with masking
                    mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(preds, Yv_orig, mask_v, seq2seq=seq2seq)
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
            mode_str = "Seq2Seq" if seq2seq else "Seq2One"
            if loss_type == "nll":
                primary_loss = val_nll_avg
                loss_display = f"{loss_type} ({distribution_type})"
            elif loss_type == "mse":
                primary_loss = val_mse_avg
                loss_display = loss_type
            elif loss_type == "mae":
                primary_loss = val_mae_avg
                loss_display = loss_type
            else:
                primary_loss = val_mae_avg
                loss_display = loss_type

            print(f"Ep {epoch+1}/{epochs} | {mode_str} | LR {current_lr:.6f} | Loss ({loss_display}) {primary_loss:.3f} | "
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
            
            # Use MAE for early stopping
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
                
            mode_str = "Seq2Seq" if seq2seq else "Seq2One"
            print(f"Ep {epoch+1}/{epochs} | {mode_str} | LR {current_lr:.6f} | Loss ({loss_type}) {history[f'train_{loss_type}'][-1]:.3f} | "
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


def evaluate_pttsd(model, test_dataloader, transform_targets=False, distribution_type="gaussian", seq2seq=True):
    """
    Evaluates a PTTSD model on test data.
    Supports both Gaussian and Student-t distributions and seq2seq/seq2one modes.
    
    Args:
        model: Trained PTTSD model
        test_dataloader: Test data loader
        transform_targets: Whether targets were log-transformed during training
        distribution_type: Type of distribution ("gaussian" or "student_t")
        seq2seq: Whether model is in sequence-to-sequence mode
    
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
    test_utterances = []  # NEW: Store utterances
    test_dfs = [] if distribution_type == "student_t" else None
    
    with torch.no_grad():
        for batch_data in test_dataloader:
            # Handle different return formats from dataloader
            if len(batch_data) == 4:
                batch_test_ids, X, Y, attention_masks, batch_utterances = batch_data
                batch_utterances = None
            else:
                batch_test_ids, X, Y, attention_masks, batch_utterances = batch_data
            
            X, Y, attention_masks, batch_utterances = X.to(device), Y.to(device), attention_masks.to(device), batch_utterances if batch_utterances is not None else None

            # Remove last dimension [B, T, 1] to [B, T]
            Y = Y.squeeze(-1)

            # Create mask for valid values
            mask = attention_masks
            
            # Handle mask based on seq2seq mode
            if not seq2seq:
                # For seq2one mode, create a simple mask that matches Y dimensions
                mask = torch.ones(Y.shape[0], Y.shape[1], device=Y.device, dtype=attention_masks.dtype)
            else:
                # For seq2seq mode, use the full attention mask
                mask = attention_masks
            
            # Apply log transformation if needed
            if transform_targets:
                Y_orig = Y.clone()
                Y = torch.where(mask.bool(), torch.log1p(Y), Y)
            else:
                Y_orig = Y
            
            if distribution_type == "evidential":
                # Evidential returns 3 values: mean, std, (gamma, alpha, beta)
                mean, std, evidential_params = model(X, attention_mask=attention_masks)
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                std = std.squeeze(-1) if std.shape[-1] == 1 else std
                gamma, alpha, beta = evidential_params
                
                # Calculate NLL with evidential distribution
                test_loss = evidential_regression_loss(
                    y_true=Y,
                    gamma=gamma.squeeze(-1) if len(gamma.shape) == 3 else gamma,
                    alpha=alpha.squeeze(-1) if len(alpha.shape) == 3 else alpha,
                    beta=beta.squeeze(-1) if len(beta.shape) == 3 else beta,
                    mu=mean,
                    mask=mask,
                    lambda_reg=0.01
                )
            elif distribution_type == "student_t":
                # Unpack 3 values for Student-t distribution
                mean, std, df = model(X, attention_mask=attention_masks)
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                std = std.squeeze(-1) if std.shape[-1] == 1 else std
                df = df.squeeze(-1) if df.shape[-1] == 1 else df
                
                # Calculate NLL with Student-t distribution
                test_loss = student_t_nll(mean, std, df, Y, mask)
            else:
                # Unpack 2 values for Gaussian distribution
                output = model(X, attention_mask=attention_masks)
                if len(output) == 2:
                    mean, std = output
                elif len(output) == 3:
                    mean, std, _ = output  # Handle case where model returns 3 values
                else:
                    raise ValueError(f"Unexpected number of outputs from model: {len(output)}")
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                # Fix: Check if std is None before trying to squeeze
                if std is not None:
                    std = std.squeeze(-1) if std.shape[-1] == 1 else std
                    # Calculate NLL with Gaussian distribution
                    test_loss = gaussian_nll(mean, std, Y, mask)
                else:
                    # For deterministic models, use MSE as proxy for loss
                    if seq2seq:
                        valid_indices = mask.bool().nonzero(as_tuple=True)
                        valid_mean = mean[valid_indices]
                        valid_Y = Y[valid_indices]
                    else:
                        valid_mean = mean.squeeze()
                        valid_Y = Y.squeeze()
                    test_loss = (valid_mean - valid_Y).pow(2).mean()
            
            test_nll += test_loss.item()
            
            # Transform back to original scale if needed
            if transform_targets:
                preds = torch.expm1(mean)
                # Fix: Scale uncertainty by derivative of expm1 only if std exists
                stds = std * (preds + 1) if std is not None else None
            else:
                preds = mean
                stds = std
            
            # Calculate metrics with masking
            mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(preds, Y_orig, mask, seq2seq=seq2seq)
            test_mae += mae
            test_mse += (rmse ** 2)
            test_rmse += rmse
            final_pred_test_maes.append(final_pred_mae)
            final_pred_test_rmses.append(final_pred_rmse)
            
            # Store predictions, ground truth, uncertainty, and masks
            test_predictions.append(preds.detach().cpu())
            test_ground_truth.append(Y_orig.detach().cpu())
            # Fix: Only store uncertainty if it exists, otherwise store zeros
            if stds is not None:
                test_uncertainty.append(stds.detach().cpu())
            else:
                # For deterministic models, store zeros with same shape as preds
                zero_uncertainty = torch.zeros_like(preds)
                test_uncertainty.append(zero_uncertainty.detach().cpu())
            test_masks.append(mask.detach().cpu())
            test_sample_ids.extend(batch_test_ids)
            
            # Store utterances if available
            if batch_utterances is not None:
                test_utterances.extend(batch_utterances)
            else:
                # Fill with None if utterances not available
                test_utterances.extend([None] * len(batch_test_ids))
            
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
        "test_sample_ids": test_sample_ids,
        "test_utterances": test_utterances
    }
    
    # Add degrees of freedom if Student-t
    if distribution_type == "student_t":
        results["test_dfs"] = concatenated_dfs
    
    print(f"Test evaluation: NLL {avg_nll:.4f} | MSE {avg_mse:.4f} | MAE {avg_mae:.4f} | "
          f"RMSE {avg_rmse:.4f} | Final MAE {final_mae:.4f} | Final RMSE {final_rmse:.4f}")
    
    return results

# def analyze_evidential_uncertainty(test_results, run_dir):
#     """
#     Analyze evidential uncertainty decomposition and calibration.
    
#     Args:
#         test_results: Dictionary containing test results with evidential parameters
#         run_dir: Directory to save analysis plots
#     """
#     if "test_alpha" not in test_results:
#         print("No evidential parameters found in test results")
#         return
    
#     # Extract results
#     predictions = test_results["test_predictions"]
#     ground_truth = test_results["test_ground_truth"]
#     uncertainty = test_results["test_uncertainty"]
#     masks = test_results.get("test_masks", None)
#     gamma = test_results["test_gamma"]
#     alpha = test_results["test_alpha"]
#     beta = test_results["test_beta"]
    
#     # Apply masks to get valid values
#     if masks is not None:
#         valid_mask = masks.bool()
#         valid_preds = predictions[valid_mask].cpu().numpy()
#         valid_gt = ground_truth[valid_mask].cpu().numpy()
#         valid_uncertainty = uncertainty[valid_mask].cpu().numpy()
#         valid_gamma = gamma[valid_mask].cpu().numpy()
#         valid_alpha = alpha[valid_mask].cpu().numpy()
#         valid_beta = beta[valid_mask].cpu().numpy()
#     else:
#         valid_preds = predictions.view(-1).cpu().numpy()
#         valid_gt = ground_truth.view(-1).cpu().numpy()
#         valid_uncertainty = uncertainty.view(-1).cpu().numpy()
#         valid_gamma = gamma.view(-1).cpu().numpy()
#         valid_alpha = alpha.view(-1).cpu().numpy()
#         valid_beta = beta.view(-1).cpu().numpy()
    
#     # Calculate absolute errors
#     errors = np.abs(valid_preds - valid_gt)
    
#     # Calculate epistemic and aleatoric uncertainty
#     aleatoric = valid_beta / (valid_alpha - 1.0 + 1e-6)  # Variance from NIG
#     epistemic = 2.0 * valid_beta / ((valid_alpha - 1.0) * valid_gamma + 1e-6)  # Epistemic component
    
#     # Create plots
#     fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
#     # 1. Uncertainty decomposition
#     axes[0, 0].scatter(aleatoric, epistemic, alpha=0.5, c=errors, cmap='viridis')
#     axes[0, 0].set_xlabel('Aleatoric Uncertainty')
#     axes[0, 0].set_ylabel('Epistemic Uncertainty')
#     axes[0, 0].set_title('Uncertainty Decomposition')
#     axes[0, 0].set_xscale('log')
#     axes[0, 0].set_yscale('log')
#     cbar = plt.colorbar(axes[0, 0].collections[0], ax=axes[0, 0])
#     cbar.set_label('Absolute Error')
    
#     # 2. Evidence vs Error
#     evidence = valid_alpha - 1.0  # Effective evidence
#     axes[0, 1].hexbin(evidence, errors, gridsize=30, cmap='Blues', mincnt=1)
#     axes[0, 1].set_xlabel('Evidence (α-1)')
#     axes[0, 1].set_ylabel('Absolute Error')
#     axes[0, 1].set_title('Evidence vs. Error')
#     axes[0, 1].set_xscale('log')
    
#     # Calculate correlation
#     evidence_error_corr = np.corrcoef(evidence, errors)[0, 1]
#     axes[0, 1].text(0.05, 0.95, f'Correlation: {evidence_error_corr:.3f}', 
#                     transform=axes[0, 1].transAxes, fontsize=12,
#                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
#     # 3. Predicted vs. Actual Error
#     axes[1, 0].hexbin(valid_uncertainty, errors, gridsize=30, cmap='Blues', mincnt=1)
#     axes[1, 0].set_xlabel('Predicted Uncertainty')
#     axes[1, 0].set_ylabel('Absolute Error')
#     axes[1, 0].set_title('Uncertainty Calibration')
    
#     # Calculate correlation
#     uncertainty_error_corr = np.corrcoef(valid_uncertainty, errors)[0, 1]
#     axes[1, 0].text(0.05, 0.95, f'Correlation: {uncertainty_error_corr:.3f}', 
#                     transform=axes[1, 0].transAxes, fontsize=12,
#                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
#     # 4. Alpha distribution
#     axes[1, 1].hist(valid_alpha, bins=50, alpha=0.7, density=True)
#     axes[1, 1].set_xlabel('Alpha (evidence + 1)')
#     axes[1, 1].set_ylabel('Density')
#     axes[1, 1].set_title('Evidence Distribution')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(run_dir, "evidential_analysis.pdf"))
#     plt.close()
    
#     # Add additional temporal analysis if data is sequential
#     if len(predictions.shape) == 3:  # [batch, seq_len, features]
#         fig, axes = plt.subplots(2, 2, figsize=(15, 10))
#         seq_len = predictions.shape[1]
        
#         # Collect temporal statistics
#         aleatoric_over_time = []
#         epistemic_over_time = []
#         uncertainty_over_time = []
#         error_over_time = []
        
#         for t in range(seq_len):
#             if masks is not None:
#                 valid_at_t = masks[:, t, 0].bool()
#                 if valid_at_t.sum() > 0:
#                     # Calculate mean values at this timestep
#                     aleatoric_t = (beta[:, t, 0][valid_at_t] / (alpha[:, t, 0][valid_at_t] - 1.0 + 1e-6)).mean().item()
#                     epistemic_t = (2.0 * beta[:, t, 0][valid_at_t] / 
#                                   ((alpha[:, t, 0][valid_at_t] - 1.0) * gamma[:, t, 0][valid_at_t] + 1e-6)).mean().item()
#                     uncertainty_t = uncertainty[:, t, 0][valid_at_t].mean().item()
#                     error_t = torch.abs(predictions[:, t, 0][valid_at_t] - 
#                                         ground_truth[:, t, 0][valid_at_t]).mean().item()
                    
#                     aleatoric_over_time.append(aleatoric_t)
#                     epistemic_over_time.append(epistemic_t)
#                     uncertainty_over_time.append(uncertainty_t)
#                     error_over_time.append(error_t)
#                 else:
#                     aleatoric_over_time.append(np.nan)
#                     epistemic_over_time.append(np.nan)
#                     uncertainty_over_time.append(np.nan)
#                     error_over_time.append(np.nan)
#             else:
#                 # Calculate mean values at this timestep
#                 aleatoric_t = (beta[:, t, 0] / (alpha[:, t, 0] - 1.0 + 1e-6)).mean().item()
#                 epistemic_t = (2.0 * beta[:, t, 0] / ((alpha[:, t, 0] - 1.0) * gamma[:, t, 0] + 1e-6)).mean().item()
#                 uncertainty_t = uncertainty[:, t, 0].mean().item()
#                 error_t = torch.abs(predictions[:, t, 0] - ground_truth[:, t, 0]).mean().item()
                
#                 aleatoric_over_time.append(aleatoric_t)
#                 epistemic_over_time.append(epistemic_t)
#                 uncertainty_over_time.append(uncertainty_t)
#                 error_over_time.append(error_t)
        
#         # Plot temporal dynamics
#         time_steps = range(len(uncertainty_over_time))
        
#         # 1. Uncertainty vs. Error over time
#         ax1 = axes[0, 0]
#         ax1.plot(time_steps, uncertainty_over_time, 'b-', label='Uncertainty')
#         ax1.set_xlabel('Time Step')
#         ax1.set_ylabel('Uncertainty', color='b')
#         ax1.tick_params(axis='y', labelcolor='b')
        
#         ax1_twin = ax1.twinx()
#         ax1_twin.plot(time_steps, error_over_time, 'r-', label='Error')
#         ax1_twin.set_ylabel('Error', color='r')
#         ax1_twin.tick_params(axis='y', labelcolor='r')
        
#         ax1.set_title('Uncertainty and Error over Time')
        
#         # 2. Aleatoric vs. Epistemic over time
#         ax2 = axes[0, 1]
#         ax2.plot(time_steps, aleatoric_over_time, 'g-', label='Aleatoric')
#         ax2.plot(time_steps, epistemic_over_time, 'm-', label='Epistemic')
#         ax2.set_xlabel('Time Step')
#         ax2.set_ylabel('Uncertainty')
#         ax2.set_title('Uncertainty Decomposition over Time')
#         ax2.legend()
        
#         # 3. Evidence over time
#         evidence_over_time = [(a - 1.0).mean().item() for a in alpha[:, :, 0].unbind(1)]
#         axes[1, 0].plot(time_steps, evidence_over_time, 'o-')
#         axes[1, 0].set_xlabel('Time Step')
#         axes[1, 0].set_ylabel('Evidence (α-1)')
#         axes[1, 0].set_title('Evidence Accumulation over Time')
        
#         # 4. Uncertainty calibration over time
#         corr_over_time = []
#         for t in range(seq_len):
#             if masks is not None:
#                 valid_at_t = masks[:, t, 0].bool()
#                 if valid_at_t.sum() > 10:  # Need enough points for correlation
#                     u_t = uncertainty[:, t, 0][valid_at_t].cpu().numpy()
#                     e_t = torch.abs(predictions[:, t, 0][valid_at_t] - 
#                                    ground_truth[:, t, 0][valid_at_t]).cpu().numpy()
#                     corr = np.corrcoef(u_t, e_t)[0, 1] if len(u_t) > 1 else np.nan
#                     corr_over_time.append(corr)
#                 else:
#                     corr_over_time.append(np.nan)
#             else:
#                 u_t = uncertainty[:, t, 0].cpu().numpy()
#                 e_t = torch.abs(predictions[:, t, 0] - ground_truth[:, t, 0]).cpu().numpy()
#                 corr = np.corrcoef(u_t, e_t)[0, 1] if len(u_t) > 1 else np.nan
#                 corr_over_time.append(corr)
        
#         valid_corrs = [c for c in corr_over_time if not np.isnan(c)]
#         if valid_corrs:
#             axes[1, 1].plot(range(len(corr_over_time)), corr_over_time, 'o-')
#             axes[1, 1].set_xlabel('Time Step')
#             axes[1, 1].set_ylabel('Correlation')
#             axes[1, 1].set_title('Uncertainty-Error Correlation over Time')
#             axes[1, 1].axhline(y=0, color='r', linestyle='--')
#         else:
#             axes[1, 1].text(0.5, 0.5, 'Insufficient data for correlation analysis', 
#                             ha='center', va='center', transform=axes[1, 1].transAxes)
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(run_dir, "evidential_temporal_analysis.pdf"))
#         plt.close()
    
#     # Print summary statistics
#     print(f"\nEvidential Uncertainty Analysis:")
#     print(f"Mean Aleatoric Uncertainty: {np.mean(aleatoric):.4f}")
#     print(f"Mean Epistemic Uncertainty: {np.mean(epistemic):.4f}")
#     print(f"Mean Evidence (α-1): {np.mean(valid_alpha-1.0):.4f}")
#     print(f"Correlation between Uncertainty and Error: {uncertainty_error_corr:.4f}")
#     print(f"Correlation between Evidence and Error: {evidence_error_corr:.4f}")

if __name__ == "__main__":
    # Import and set up config
    cfg = ImprovedBayesianLSTMConfig()
    print(f"PTTSD config:\n{cfg}")
       
    # Set random seed for reproducibility
    set_seed(seed=cfg.seed)
    print(f"Random seed set to {cfg.seed}")

    # Get data loaders - adjust label_per_utterance based on seq2seq mode
    label_per_utterance = cfg.label_per_utterance if cfg.seq2seq else False
    
    train_dl = get_sequence_dataloader(
        batch_size=cfg.batch_size,
        split="train",
        shuffle=cfg.shuffle,
        dataset_dir=cfg.dataset_dir,
        label_file_path=cfg.label_file,
        model_name=cfg.model_name,
        model_type=cfg.model_type,
        sum_labels=cfg.sum_labels,
        label_per_utterance=label_per_utterance,
        use_sliding_window=cfg.use_sliding_window,
        window_size=cfg.window_size,
        window_stride=cfg.window_stride,
        seq2seq=cfg.seq2seq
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
        label_per_utterance=label_per_utterance,
        use_sliding_window=cfg.use_sliding_window,
        window_size=cfg.window_size,
        window_stride=cfg.window_stride,
        seq2seq=cfg.seq2seq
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
        label_per_utterance=label_per_utterance,
        use_sliding_window=cfg.use_sliding_window,
        window_size=cfg.window_size,
        window_stride=cfg.window_stride,
        seq2seq=cfg.seq2seq
    )
    
    # Get embedding dimension from data
    embed_dim = next(iter(train_dl))[1].size(2)
    seq_len = next(iter(train_dl))[1].size(1)
    
    # Create model - using improved PTTSD architecture
    model = ProbabilisticLSTM(
        embed_dim=embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        bidirectional=cfg.bidirectional,
        num_outputs=cfg.label_dim,
        dropout=cfg.dropout,
        distribution_type=cfg.distribution_type,
        uncertainty_conditioning=cfg.uncertainty_conditioning,
        seq2seq=cfg.seq2seq
    )
    
    print(summary(model, input_size=(cfg.batch_size, seq_len, embed_dim)))
    
    # Train the model
    history = train_pttsd(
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
        nll_gamma=cfg.nll_gamma,
        use_uncertainty_regularization=cfg.use_uncertainty_regularization,
        temporal_smooth_weight=cfg.temporal_smooth_weight,
        diversity_weight=cfg.diversity_weight,
        calibration_weight=cfg.calibration_weight,
        seq2seq=cfg.seq2seq
    )
    
    # Save model and metrics
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("training_runs", f"pttsd_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(run_dir, "pttsd_model.pth"))
    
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
    
    # Collect and visualize training predictions
    print("\nCollecting training predictions for visualization...")
    train_predictions = collect_predictions_during_training(
        model=model,
        dataloader=train_dl,
        transform_targets=cfg.transform_targets,
        distribution_type=cfg.distribution_type,
        max_samples=50,
        seq2seq=cfg.seq2seq
    )
    
    if train_predictions:
        print("Plotting training predictions...")
        train_save_path = os.path.join(run_dir, "train_predictions.pdf")
        plot_predictions_with_uncertainty(
            predictions=train_predictions["predictions"],
            ground_truth=train_predictions["ground_truth"],
            uncertainty=train_predictions["uncertainty"],
            sample_ids=train_predictions["sample_ids"],
            masks=train_predictions["masks"],
            title_prefix="Train",
            save_path=train_save_path,
            num_samples=5,
            seed=cfg.seed,
            seq2seq=cfg.seq2seq
        )
        print(f"Saved training prediction plots to {train_save_path}")
    
    # Collect and visualize validation predictions
    if val_dl:
        print("Collecting validation predictions for visualization...")
        val_predictions = collect_predictions_during_training(
            model=model,
            dataloader=val_dl,
            transform_targets=cfg.transform_targets,
            distribution_type=cfg.distribution_type,
            max_samples=50,
            seq2seq=cfg.seq2seq
        )
        
        if val_predictions:
            print("Plotting validation predictions...")
            val_save_path = os.path.join(run_dir, "validation_predictions.pdf")
            plot_predictions_with_uncertainty(
                predictions=val_predictions["predictions"],
                ground_truth=val_predictions["ground_truth"],
                uncertainty=val_predictions["uncertainty"],
                sample_ids=val_predictions["sample_ids"],
                masks=val_predictions["masks"],
                title_prefix="Validation",
                save_path=val_save_path,
                num_samples=5,
                seed=cfg.seed,
                seq2seq=cfg.seq2seq
            )
            print(f"Saved validation prediction plots to {val_save_path}")
    
    # Evaluate on test set
    print("\nEvaluating model on test set...")
    test_results = evaluate_pttsd(
        model=model,
        test_dataloader=test_dl,
        transform_targets=cfg.transform_targets,
        distribution_type=cfg.distribution_type,
        seq2seq=cfg.seq2seq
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
    
    # Save test predictions and create comprehensive CSV files
    if "test_predictions" in test_results:
        # Create predictions directory
        pred_dir = os.path.join(run_dir, 'predictions')
        os.makedirs(pred_dir, exist_ok=True)
        
        # Save all predictions to CSV files
        for split_name, split_predictions in [
            ("train", train_predictions),
            ("validation", val_predictions if val_dl else None),
            ("test", test_results)
        ]:
            if split_predictions is None:
                continue
                
            records = []
            pred_key = "predictions" if split_name != "test" else "test_predictions"
            gt_key = "ground_truth" if split_name != "test" else "test_ground_truth"
            uncert_key = "uncertainty" if split_name != "test" else "test_uncertainty"
            ids_key = "sample_ids" if split_name != "test" else "test_sample_ids"
            utterances_key = "utterances" if split_name != "test" else "test_utterances"
            
            predictions_tensor = split_predictions[pred_key]
            ground_truth_tensor = split_predictions[gt_key]
            uncertainty_tensor = split_predictions[uncert_key]
            sample_ids_list = split_predictions[ids_key]
            utterances_list = split_predictions.get(utterances_key, [None] * len(sample_ids_list))
            
            for i, participant_id in enumerate(sample_ids_list):
                # Get utterances for this participant (could be a list or single value)
                participant_utterances = utterances_list[i] if i < len(utterances_list) else None
                
                # Handle case where utterances might be a list per participant
                if isinstance(participant_utterances, list):
                    utterances_for_timesteps = participant_utterances
                else:
                    # If single utterance or None, repeat for all timesteps
                    utterances_for_timesteps = [participant_utterances] * predictions_tensor.shape[1]
                
                # For each timestep
                for t in range(predictions_tensor.shape[1]):
                    # Get utterance for this timestep, handling potential mismatches
                    utterance_text = (utterances_for_timesteps[t] 
                                    if t < len(utterances_for_timesteps) 
                                    else utterances_for_timesteps[0] if utterances_for_timesteps 
                                    else None)
                    
                    records.append({
                        'participant_id': participant_id,
                        'timestep': t,
                        'prediction': predictions_tensor[i, t, 0].item(),
                        'ground_truth': ground_truth_tensor[i, t, 0].item(),
                        'uncertainty': uncertainty_tensor[i, t, 0].item(),
                        'utterance_text': utterance_text,  # NEW: Include utterance text
                        'source': split_name
                    })
            
            # Create DataFrame and save to CSV
            pred_df = pd.DataFrame(records)
            csv_file = os.path.join(pred_dir, f'predictions_{split_name}.csv')
            pred_df.to_csv(csv_file, index=False)
            print(f"Saved {split_name} predictions to {csv_file}")
        
        # Plot test predictions with uncertainty (using unified function)
        print("Plotting test predictions...")
        test_save_path = os.path.join(run_dir, "test_predictions.pdf")
        plot_predictions_with_uncertainty(
            predictions=test_results["test_predictions"],
            ground_truth=test_results["test_ground_truth"],
            uncertainty=test_results["test_uncertainty"],
            sample_ids=test_results["test_sample_ids"],
            masks=test_results.get("test_masks"),
            title_prefix="Test",
            save_path=test_save_path,
            num_samples=5,
            seed=cfg.seed,
            seq2seq=cfg.seq2seq
        )
        print(f"Saved test prediction plots to {test_save_path}")
        
        # Analyze uncertainty calibration
        analyze_uncertainty_calibration(test_results, run_dir, seq2seq=cfg.seq2seq)
        print(f"Saved uncertainty calibration analysis to {os.path.join(run_dir, 'uncertainty_calibration_analysis.pdf')}")
        
        if cfg.distribution_type == "evidential":
            analyze_evidential_uncertainty(test_results, run_dir)
            print(f"Saved evidential analysis to {os.path.join(run_dir, 'evidential_analysis.pdf')}")
    
    # Plot all metrics using refactored functions
    plot_training_metrics(history, run_dir)
    print(f"Saved training metrics plot to {os.path.join(run_dir, 'train_val_metrics.pdf')}")
    
    plot_final_prediction_metrics(history, run_dir)
    print(f"Saved final prediction metrics plot to {os.path.join(run_dir, 'final_metrics.pdf')}")
    
    plot_learning_rate_schedule(history, run_dir)
    print(f"Saved learning rate schedule plot to {os.path.join(run_dir, 'learning_rate_schedule.pdf')}")
    
    # Plot uncertainty vs error correlation using refactored function
    if "test_predictions" in test_results:
        corr = plot_uncertainty_vs_error_correlation(test_results, run_dir)
        print(f"Saved uncertainty vs error correlation plot to {os.path.join(run_dir, 'uncertainty_vs_error.pdf')}")
        
    print(f"\nTest metrics: NLL={test_results['test_nll']:.4f}, MAE={test_results['test_mae']:.4f}, "
          f"RMSE={test_results['test_rmse']:.4f}, Final MAE={test_results['final_test_mae']:.4f}, "
          f"Final RMSE={test_results['final_test_rmse']:.4f}")
    
    print("\nPTTSD training and evaluation complete!")