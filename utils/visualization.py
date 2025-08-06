import torch
import os
import matplotlib.pyplot as plt
import numpy as np
import random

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
 
def plot_predictions_with_uncertainty(predictions, ground_truth, uncertainty, sample_ids, masks=None, 
                                    title_prefix="", save_path=None, num_samples=5, seed=42, seq2seq=True):
    """
    Plot predictions vs ground truth with uncertainty bands.
    For seq2seq: temporal plots with uncertainty bands
    For seq2one: scatter plots and distribution analysis
    
    Args:
        predictions: Tensor of predictions [batch_size, seq_len, 1]
        ground_truth: Tensor of ground truth values [batch_size, seq_len, 1]
        uncertainty: Tensor of uncertainty values [batch_size, seq_len, 1]
        sample_ids: List of sample identifiers
        masks: Optional mask tensor [batch_size, seq_len, 1]
        title_prefix: Prefix for plot titles (e.g., "Train", "Validation", "Test")
        save_path: Path to save the plot
        num_samples: Maximum number of samples to plot
        seed: Random seed for consistent sample selection
        seq2seq: Whether model is in sequence-to-sequence mode
    
    Returns:
        Figure object
    """
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Check if we have predictions
    if predictions is None:
        print(f"No {title_prefix.lower()} predictions available to plot")
        return None
    
    if not seq2seq:
        # For seq2one mode, create alternative visualizations
        return plot_seq2one_predictions(predictions, ground_truth, uncertainty, sample_ids, 
                                      title_prefix, save_path, num_samples, seed)
    
    # Original seq2seq plotting logic continues below...
    # Determine how many samples to plot (min of available or requested)
    available_samples = len(sample_ids)
    num_to_plot = min(num_samples, available_samples)
    
    # Select random sample indices
    sample_indices = random.sample(range(available_samples), num_to_plot)
    
    # Pre-calculate global y-axis limits for consistent scaling
    all_valid_values = []
    all_valid_uncertainties = []
    
    for idx in sample_indices:
        # Extract data for this sample
        pred = predictions[idx, :, 0].cpu().numpy()
        gt = ground_truth[idx, :, 0].cpu().numpy()
        uncert = uncertainty[idx, :, 0].cpu().numpy()
        
        # Use mask if available, otherwise filter by non-zero ground truth
        if masks is not None:
            valid_mask = masks[idx, :, 0].cpu().numpy() > 0.5
        else:
            valid_mask = ~np.isclose(gt, 0.0)
        
        if np.any(valid_mask):
            valid_pred = pred[valid_mask]
            valid_gt = gt[valid_mask]
            valid_uncert = uncert[valid_mask]
            
            # Collect all valid values including uncertainty bounds
            all_valid_values.extend(valid_pred)
            all_valid_values.extend(valid_gt)
            all_valid_values.extend(valid_pred + valid_uncert)  # Upper bound
            all_valid_values.extend(valid_pred - valid_uncert)  # Lower bound
            all_valid_uncertainties.extend(valid_uncert)
    
    # Calculate global y-axis limits with some padding
    if all_valid_values:
        y_min = min(all_valid_values)
        y_max = max(all_valid_values)
        y_range = y_max - y_min
        y_padding = 0.05 * y_range  # 5% padding
        global_y_min = y_min - y_padding
        global_y_max = y_max + y_padding
    else:
        global_y_min, global_y_max = 0, 1
    
    # Create a figure with subplots for each sample
    fig, axes = plt.subplots(num_to_plot, 1, figsize=(12, 3*num_to_plot))
    if num_to_plot == 1:
        axes = [axes]  # Make axes iterable if only one subplot
    
    # Plot each sample
    for i, idx in enumerate(sample_indices):
        ax = axes[i]
        
        # Extract data for this sample
        seq_len = predictions.shape[1]
        time_steps = range(seq_len)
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
            ax.set_ylim(global_y_min, global_y_max)  # Set consistent y-limits even for empty plots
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
        ax.set_title(f'{title_prefix} Sample: {sample_ids[idx]} (Seq2Seq)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Set consistent y-axis limits for all subplots
        ax.set_ylim(global_y_min, global_y_max)
    
    plt.tight_layout()
    
    # Save the figure if path provided
    if save_path:
        plt.savefig(save_path)
        plt.close()  # Close to free memory
    
    return fig


def plot_seq2one_predictions(predictions, ground_truth, uncertainty, sample_ids, 
                           title_prefix="", save_path=None, num_samples=5, seed=42):
    """
    Plot seq2one predictions using scatter plots and distribution analysis.
    
    Args:
        predictions: Tensor of predictions [batch_size, seq_len, 1] (only first element used)
        ground_truth: Tensor of ground truth values [batch_size, seq_len, 1] 
        uncertainty: Tensor of uncertainty values [batch_size, seq_len, 1]
        sample_ids: List of sample identifiers
        title_prefix: Prefix for plot titles
        save_path: Path to save the plot
        num_samples: Number of samples to show in detailed view
        seed: Random seed for sample selection
    
    Returns:
        Figure object
    """
    random.seed(seed)
    
    # Extract the single predictions (first timestep for each sample)
    pred_values = predictions[:, 0, 0].cpu().numpy()
    gt_values = ground_truth[:, 0, 0].cpu().numpy()
    uncert_values = uncertainty[:, 0, 0].cpu().numpy()
    
    # Calculate errors
    errors = np.abs(pred_values - gt_values)
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Prediction vs Ground Truth scatter plot
    ax1 = axes[0, 0]
    scatter = ax1.scatter(gt_values, pred_values, c=uncert_values, cmap='viridis', 
                         alpha=0.6, s=50)
    
    # Add perfect prediction line
    min_val = min(gt_values.min(), pred_values.min())
    max_val = max(gt_values.max(), pred_values.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, 
             label='Perfect Prediction')
    
    ax1.set_xlabel('Ground Truth')
    ax1.set_ylabel('Predictions')
    ax1.set_title(f'{title_prefix} Predictions vs Ground Truth (Seq2One)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar1 = plt.colorbar(scatter, ax=ax1)
    cbar1.set_label('Uncertainty')
    
    # Calculate and display correlation
    correlation = np.corrcoef(gt_values, pred_values)[0, 1]
    ax1.text(0.05, 0.95, f'Correlation: {correlation:.3f}\nMAE: {np.mean(errors):.3f}', 
             transform=ax1.transAxes, fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 2. Error vs Uncertainty scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(uncert_values, errors, alpha=0.6, s=50, color='#1f77b4')
    ax2.set_xlabel('Predicted Uncertainty')
    ax2.set_ylabel('Absolute Error')
    ax2.set_title(f'{title_prefix} Uncertainty vs Error')
    ax2.grid(True, alpha=0.3)
    
    # Calculate and display correlation
    uncert_error_corr = np.corrcoef(uncert_values, errors)[0, 1]
    ax2.text(0.05, 0.95, f'Correlation: {uncert_error_corr:.3f}', 
             transform=ax2.transAxes, fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 3. Distribution of predictions and ground truth
    ax3 = axes[1, 0]
    ax3.hist(gt_values, bins=30, alpha=0.5, label='Ground Truth', color='#2ca02c', density=True)
    ax3.hist(pred_values, bins=30, alpha=0.5, label='Predictions', color='#1f77b4', density=True)
    ax3.set_xlabel('Value')
    ax3.set_ylabel('Density')
    ax3.set_title(f'{title_prefix} Value Distributions')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Detailed view of selected samples
    ax4 = axes[1, 1]
    
    # Select samples to show in detail
    available_samples = len(sample_ids)
    num_to_show = min(num_samples, available_samples)
    sample_indices = random.sample(range(available_samples), num_to_show)
    
    x_positions = range(num_to_show)
    selected_preds = [pred_values[i] for i in sample_indices]
    selected_gts = [gt_values[i] for i in sample_indices]
    selected_uncerts = [uncert_values[i] for i in sample_indices]
    selected_ids = [sample_ids[i] for i in sample_indices]
    
    # Plot ground truth as bars
    ax4.bar([x - 0.2 for x in x_positions], selected_gts, width=0.4, 
            alpha=0.7, label='Ground Truth', color='#2ca02c')
    
    # Plot predictions with error bars
    ax4.bar([x + 0.2 for x in x_positions], selected_preds, width=0.4, 
            alpha=0.7, label='Predictions', color='#1f77b4')
    ax4.errorbar([x + 0.2 for x in x_positions], selected_preds, 
                yerr=selected_uncerts, fmt='none', color='black', 
                capsize=5, capthick=2, label='Uncertainty (±1σ)')
    
    ax4.set_xlabel('Sample Index')
    ax4.set_ylabel('Value')
    ax4.set_title(f'{title_prefix} Individual Samples (Seq2One)')
    ax4.set_xticks(x_positions)
    ax4.set_xticklabels([f'{i}\n{selected_ids[i]}' for i in range(num_to_show)], 
                        rotation=45, ha='right')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the figure if path provided
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    
    return fig

def collect_predictions_during_training(model, dataloader, transform_targets=False, 
                                      distribution_type="gaussian", max_samples=50, seq2seq=True):
    """
    Collect predictions from a subset of data for visualization during training.
    
    Args:
        model: Trained model
        dataloader: Data loader
        transform_targets: Whether targets were log-transformed during training
        distribution_type: Type of distribution
        max_samples: Maximum number of samples to collect
        seq2seq: Whether model is in sequence-to-sequence mode
    
    Returns:
        Dictionary with predictions, ground truth, uncertainty, sample_ids, masks, and utterances
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    predictions = []
    ground_truth = []
    uncertainty = []
    sample_ids = []
    masks = []
    utterances = []  # NEW: Store utterances
    
    collected_samples = 0
    
    with torch.no_grad():
        for batch_data in dataloader:
            if collected_samples >= max_samples:
                break
            
            # Handle different return formats from dataloader
            if len(batch_data) == 4:
                batch_sample_ids, X, Y, attention_mask = batch_data
                batch_utterances = [None] * len(batch_sample_ids)  # Fill with None if not available
            elif len(batch_data) == 5:
                batch_sample_ids, X, Y, attention_mask, batch_utterances = batch_data
            else:
                raise ValueError(f"Unexpected dataloader output format: {len(batch_data)} items")
                
            X, Y, attention_mask = X.to(device), Y.to(device), attention_mask.to(device)
            
            # Remove last dimension [B, T, 1] to [B, T]
            Y = Y.squeeze(-1)
            mask = attention_mask
            
            # Handle target and mask preparation for seq2one mode - EXACTLY as in training
            if not seq2seq:
                # For seq2one mode, create a simple mask that matches Y dimensions
                mask = torch.ones(Y.shape[0], Y.shape[1], device=Y.device, dtype=attention_mask.dtype)
            else:
                # For seq2seq mode, use the full attention mask
                mask = attention_mask
            
            # Apply log transformation if needed - EXACTLY as in training
            if transform_targets:
                Y_orig = Y.clone()
                Y = torch.where(mask.bool(), torch.log1p(Y), Y)
            else:
                Y_orig = Y
            
            # Get predictions based on distribution type
            if distribution_type == "evidential":
                mean, std, evidential_params = model(X, attention_mask=attention_mask)
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                std = std.squeeze(-1) if std.shape[-1] == 1 else std
            elif distribution_type == "student_t":
                mean, std, df = model(X, attention_mask=attention_mask)
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                std = std.squeeze(-1) if std.shape[-1] == 1 else std
            else:  # gaussian
                output = model(X, attention_mask=attention_mask)
                if len(output) == 2:
                    mean, std = output
                elif len(output) == 3:
                    mean, std, _ = output
                else:
                    raise ValueError(f"Unexpected number of outputs: {len(output)}")
                mean = mean.squeeze(-1) if mean.shape[-1] == 1 else mean
                std = std.squeeze(-1) if std.shape[-1] == 1 else std
            
            # Transform back to original scale if needed
            if transform_targets:
                preds = torch.expm1(mean)
                stds = std * (preds + 1)
            else:
                preds = mean
                stds = std
            
            # Store results (only take what we need)
            batch_size = X.shape[0]
            samples_to_take = min(batch_size, max_samples - collected_samples)
            
            predictions.append(preds[:samples_to_take].detach().cpu().unsqueeze(-1))
            ground_truth.append(Y_orig[:samples_to_take].detach().cpu().unsqueeze(-1))
            uncertainty.append(stds[:samples_to_take].detach().cpu().unsqueeze(-1))
            masks.append(mask[:samples_to_take].detach().cpu().unsqueeze(-1))
            sample_ids.extend(batch_sample_ids[:samples_to_take])
            
            # Store utterances
            if batch_utterances is not None:
                utterances.extend(batch_utterances[:samples_to_take])
            else:
                utterances.extend([None] * samples_to_take)
            
            collected_samples += samples_to_take
            
            # Break after first batch for debugging
            break
    
    if predictions:
        # Pad and concatenate
        padded_predictions = pad_tensors_to_max_length(predictions)
        padded_ground_truth = pad_tensors_to_max_length(ground_truth)
        padded_uncertainty = pad_tensors_to_max_length(uncertainty)
        padded_masks = pad_tensors_to_max_length(masks)
        
        return {
            "predictions": torch.cat(padded_predictions, dim=0),
            "ground_truth": torch.cat(padded_ground_truth, dim=0),
            "uncertainty": torch.cat(padded_uncertainty, dim=0),
            "masks": torch.cat(padded_masks, dim=0),
            "sample_ids": sample_ids,
            "utterances": utterances
        }
    else:
        return None


def plot_final_predictions(test_results, run_dir, num_samples=5, seed=42):
    """
    Plot test predictions vs ground truth with uncertainty bands.
    Updated to use the unified plotting function.
    """
    save_path = os.path.join(run_dir, "test_predictions.pdf")
    return plot_predictions_with_uncertainty(
        predictions=test_results.get("test_predictions"),
        ground_truth=test_results.get("test_ground_truth"),
        uncertainty=test_results.get("test_uncertainty"),
        sample_ids=test_results.get("test_sample_ids", []),
        masks=test_results.get("test_masks"),
        title_prefix="Test",
        save_path=save_path,
        num_samples=num_samples,
        seed=seed
    )


def analyze_evidential_uncertainty(test_results, run_dir):
    """
    Analyze evidential uncertainty decomposition and calibration.
    
    Args:
        test_results: Dictionary containing test results with evidential parameters
        run_dir: Directory to save analysis plots
    """
    if "test_alpha" not in test_results:
        print("No evidential parameters found in test results")
        return
    
    # Extract results
    predictions = test_results["test_predictions"]
    ground_truth = test_results["test_ground_truth"]
    uncertainty = test_results["test_uncertainty"]
    masks = test_results.get("test_masks", None)
    gamma = test_results["test_gamma"]
    alpha = test_results["test_alpha"]
    beta = test_results["test_beta"]
    
    # Apply masks to get valid values
    if masks is not None:
        valid_mask = masks.bool()
        valid_preds = predictions[valid_mask].cpu().numpy()
        valid_gt = ground_truth[valid_mask].cpu().numpy()
        valid_uncertainty = uncertainty[valid_mask].cpu().numpy()
        valid_gamma = gamma[valid_mask].cpu().numpy()
        valid_alpha = alpha[valid_mask].cpu().numpy()
        valid_beta = beta[valid_mask].cpu().numpy()
    else:
        valid_preds = predictions.view(-1).cpu().numpy()
        valid_gt = ground_truth.view(-1).cpu().numpy()
        valid_uncertainty = uncertainty.view(-1).cpu().numpy()
        valid_gamma = gamma.view(-1).cpu().numpy()
        valid_alpha = alpha.view(-1).cpu().numpy()
        valid_beta = beta.view(-1).cpu().numpy()
    
    # Calculate absolute errors
    errors = np.abs(valid_preds - valid_gt)
    
    # Calculate epistemic and aleatoric uncertainty
    aleatoric = valid_beta / (valid_alpha - 1.0 + 1e-6)  # Variance from NIG
    epistemic = 2.0 * valid_beta / ((valid_alpha - 1.0) * valid_gamma + 1e-6)  # Epistemic component
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Uncertainty decomposition
    axes[0, 0].scatter(aleatoric, epistemic, alpha=0.5, c=errors, cmap='viridis')
    axes[0, 0].set_xlabel('Aleatoric Uncertainty')
    axes[0, 0].set_ylabel('Epistemic Uncertainty')
    axes[0, 0].set_title('Uncertainty Decomposition')
    axes[0, 0].set_xscale('log')
    axes[0, 0].set_yscale('log')
    cbar = plt.colorbar(axes[0, 0].collections[0], ax=axes[0, 0])
    cbar.set_label('Absolute Error')
    
    # 2. Evidence vs Error
    evidence = valid_alpha - 1.0  # Effective evidence
    axes[0, 1].hexbin(evidence, errors, gridsize=30, cmap='Blues', mincnt=1)
    axes[0, 1].set_xlabel('Evidence (α-1)')
    axes[0, 1].set_ylabel('Absolute Error')
    axes[0, 1].set_title('Evidence vs. Error')
    axes[0, 1].set_xscale('log')
    
    # Calculate correlation
    evidence_error_corr = np.corrcoef(evidence, errors)[0, 1]
    axes[0, 1].text(0.05, 0.95, f'Correlation: {evidence_error_corr:.3f}', 
                    transform=axes[0, 1].transAxes, fontsize=12,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 3. Predicted vs. Actual Error
    axes[1, 0].hexbin(valid_uncertainty, errors, gridsize=30, cmap='Blues', mincnt=1)
    axes[1, 0].set_xlabel('Predicted Uncertainty')
    axes[1, 0].set_ylabel('Absolute Error')
    axes[1, 0].set_title('Uncertainty Calibration')
    
    # Calculate correlation
    uncertainty_error_corr = np.corrcoef(valid_uncertainty, errors)[0, 1]
    axes[1, 0].text(0.05, 0.95, f'Correlation: {uncertainty_error_corr:.3f}', 
                    transform=axes[1, 0].transAxes, fontsize=12,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 4. Alpha distribution
    axes[1, 1].hist(valid_alpha, bins=50, alpha=0.7, density=True)
    axes[1, 1].set_xlabel('Alpha (evidence + 1)')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('Evidence Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "evidential_analysis.pdf"))
    plt.close()
    
    # Add additional temporal analysis if data is sequential
    if len(predictions.shape) == 3:  # [batch, seq_len, features]
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        seq_len = predictions.shape[1]
        
        # Collect temporal statistics
        aleatoric_over_time = []
        epistemic_over_time = []
        uncertainty_over_time = []
        error_over_time = []
        
        for t in range(seq_len):
            if masks is not None:
                valid_at_t = masks[:, t, 0].bool()
                if valid_at_t.sum() > 0:
                    # Calculate mean values at this timestep
                    aleatoric_t = (beta[:, t, 0][valid_at_t] / (alpha[:, t, 0][valid_at_t] - 1.0 + 1e-6)).mean().item()
                    epistemic_t = (2.0 * beta[:, t, 0][valid_at_t] / 
                                  ((alpha[:, t, 0][valid_at_t] - 1.0) * gamma[:, t, 0][valid_at_t] + 1e-6)).mean().item()
                    uncertainty_t = uncertainty[:, t, 0][valid_at_t].mean().item()
                    error_t = torch.abs(predictions[:, t, 0][valid_at_t] - 
                                        ground_truth[:, t, 0][valid_at_t]).mean().item()
                    
                    aleatoric_over_time.append(aleatoric_t)
                    epistemic_over_time.append(epistemic_t)
                    uncertainty_over_time.append(uncertainty_t)
                    error_over_time.append(error_t)
                else:
                    aleatoric_over_time.append(np.nan)
                    epistemic_over_time.append(np.nan)
                    uncertainty_over_time.append(np.nan)
                    error_over_time.append(np.nan)
            else:
                # Calculate mean values at this timestep
                aleatoric_t = (beta[:, t, 0] / (alpha[:, t, 0] - 1.0 + 1e-6)).mean().item()
                epistemic_t = (2.0 * beta[:, t, 0] / ((alpha[:, t, 0] - 1.0) * gamma[:, t, 0] + 1e-6)).mean().item()
                uncertainty_t = uncertainty[:, t, 0].mean().item()
                error_t = torch.abs(predictions[:, t, 0] - ground_truth[:, t, 0]).mean().item()
                
                aleatoric_over_time.append(aleatoric_t)
                epistemic_over_time.append(epistemic_t)
                uncertainty_over_time.append(uncertainty_t)
                error_over_time.append(error_t)
        
        # Plot temporal dynamics
        time_steps = range(len(uncertainty_over_time))
        
        # 1. Uncertainty vs. Error over time
        ax1 = axes[0, 0]
        ax1.plot(time_steps, uncertainty_over_time, 'b-', label='Uncertainty')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Uncertainty', color='b')
        ax1.tick_params(axis='y', labelcolor='b')
        
        ax1_twin = ax1.twinx()
        ax1_twin.plot(time_steps, error_over_time, 'r-', label='Error')
        ax1_twin.set_ylabel('Error', color='r')
        ax1_twin.tick_params(axis='y', labelcolor='r')
        
        ax1.set_title('Uncertainty and Error over Time')
        
        # 2. Aleatoric vs. Epistemic over time
        ax2 = axes[0, 1]
        ax2.plot(time_steps, aleatoric_over_time, 'g-', label='Aleatoric')
        ax2.plot(time_steps, epistemic_over_time, 'm-', label='Epistemic')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Uncertainty')
        ax2.set_title('Uncertainty Decomposition over Time')
        ax2.legend()
        
        # 3. Evidence over time
        evidence_over_time = [(a - 1.0).mean().item() for a in alpha[:, :, 0].unbind(1)]
        axes[1, 0].plot(time_steps, evidence_over_time, 'o-')
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_ylabel('Evidence (α-1)')
        axes[1, 0].set_title('Evidence Accumulation over Time')
        
        # 4. Uncertainty calibration over time
        corr_over_time = []
        for t in range(seq_len):
            if masks is not None:
                valid_at_t = masks[:, t, 0].bool()
                if valid_at_t.sum() > 10:  # Need enough points for correlation
                    u_t = uncertainty[:, t, 0][valid_at_t].cpu().numpy()
                    e_t = torch.abs(predictions[:, t, 0][valid_at_t] - 
                                   ground_truth[:, t, 0][valid_at_t]).cpu().numpy()
                    corr = np.corrcoef(u_t, e_t)[0, 1] if len(u_t) > 1 else np.nan
                    corr_over_time.append(corr)
                else:
                    corr_over_time.append(np.nan)
            else:
                u_t = uncertainty[:, t, 0].cpu().numpy()
                e_t = torch.abs(predictions[:, t, 0] - ground_truth[:, t, 0]).cpu().numpy()
                corr = np.corrcoef(u_t, e_t)[0, 1] if len(u_t) > 1 else np.nan
                corr_over_time.append(corr)
        
        valid_corrs = [c for c in corr_over_time if not np.isnan(c)]
        if valid_corrs:
            axes[1, 1].plot(range(len(corr_over_time)), corr_over_time, 'o-')
            axes[1, 1].set_xlabel('Time Step')
            axes[1, 1].set_ylabel('Correlation')
            axes[1, 1].set_title('Uncertainty-Error Correlation over Time')
            axes[1, 1].axhline(y=0, color='r', linestyle='--')
        else:
            axes[1, 1].text(0.5, 0.5, 'Insufficient data for correlation analysis', 
                            ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "evidential_temporal_analysis.pdf"))
        plt.close()
    
    # Print summary statistics
    print(f"\nEvidential Uncertainty Analysis:")
    print(f"Mean Aleatoric Uncertainty: {np.mean(aleatoric):.4f}")
    print(f"Mean Epistemic Uncertainty: {np.mean(epistemic):.4f}")
    print(f"Mean Evidence (α-1): {np.mean(valid_alpha-1.0):.4f}")
    print(f"Correlation between Uncertainty and Error: {uncertainty_error_corr:.4f}")
    print(f"Correlation between Evidence and Error: {evidence_error_corr:.4f}")


def analyze_uncertainty_calibration(test_results, run_dir, seq2seq=True):
    """
    Analyze the quality of uncertainty calibration.
    
    Args:
        test_results: Dictionary containing test results
        run_dir: Directory to save analysis plots
        seq2seq: Whether model is in sequence-to-sequence mode
    """
    if "test_predictions" not in test_results:
        print("No test predictions available for calibration analysis")
        return
    
    predictions = test_results["test_predictions"]
    ground_truth = test_results["test_ground_truth"]
    uncertainty = test_results["test_uncertainty"]
    masks = test_results.get("test_masks", None)
    
    # Flatten all valid predictions
    if masks is not None:
        valid_mask = masks.bool()
        valid_preds = predictions[valid_mask].cpu().numpy()
        valid_gt = ground_truth[valid_mask].cpu().numpy()
        valid_uncertainty = uncertainty[valid_mask].cpu().numpy()
    else:
        if seq2seq:
            valid_preds = predictions.view(-1).cpu().numpy()
            valid_gt = ground_truth.view(-1).cpu().numpy()
            valid_uncertainty = uncertainty.view(-1).cpu().numpy()
        else:
            # For seq2one, only take the first prediction from each sequence
            valid_preds = predictions[:, 0, 0].cpu().numpy()
            valid_gt = ground_truth[:, 0, 0].cpu().numpy()
            valid_uncertainty = uncertainty[:, 0, 0].cpu().numpy()
    
    # Calculate absolute errors
    errors = np.abs(valid_preds - valid_gt)
    
    # Set larger font sizes
    plt.rcParams.update({'font.size': 14})
    
    # Create calibration plot - adjust layout based on seq2seq mode
    if seq2seq and len(predictions.shape) == 3:
        # seq2seq with temporal data - use 2x2 layout
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        has_temporal = True
    else:
        # seq2one or no temporal data - use 2x2 layout but skip temporal plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        has_temporal = False
    
    # 1. Uncertainty vs Error scatter
    axes[0, 0].hexbin(valid_uncertainty, errors, gridsize=30, cmap='Blues', mincnt=1)
    axes[0, 0].set_xlabel('Predicted Uncertainty', fontsize=16)
    axes[0, 0].set_ylabel('Absolute Error', fontsize=16)
    axes[0, 0].tick_params(axis='both', which='major', labelsize=14)
    
    # Calculate and display correlation
    correlation = np.corrcoef(valid_uncertainty, errors)[0, 1]
    axes[0, 0].text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
                    transform=axes[0, 0].transAxes, fontsize=14,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 2. Residual Plot
    residuals = valid_preds - valid_gt
    scatter = axes[0, 1].scatter(valid_preds, residuals, alpha=0.5, c=valid_uncertainty, cmap='viridis')
    axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[0, 1].set_xlabel('Predictions', fontsize=16)
    axes[0, 1].set_ylabel('Residuals (Pred - True)', fontsize=16)
    axes[0, 1].tick_params(axis='both', which='major', labelsize=14)
    cbar = plt.colorbar(scatter, ax=axes[0, 1])
    cbar.set_label('Uncertainty', fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    
    # 3. Calibration reliability diagram
    n_bins = 10
    bin_boundaries = np.linspace(valid_uncertainty.min(), valid_uncertainty.max(), n_bins + 1)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
    
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []
    
    for i in range(n_bins):
        mask = (valid_uncertainty >= bin_boundaries[i]) & (valid_uncertainty < bin_boundaries[i + 1])
        if i == n_bins - 1:  # Include the last boundary in the last bin
            mask = (valid_uncertainty >= bin_boundaries[i]) & (valid_uncertainty <= bin_boundaries[i + 1])
        
        if np.sum(mask) > 0:
            bin_accuracy = np.mean(errors[mask])
            bin_confidence = np.mean(valid_uncertainty[mask])
            bin_count = np.sum(mask)
            
            bin_accuracies.append(bin_accuracy)
            bin_confidences.append(bin_confidence)
            bin_counts.append(bin_count)
        else:
            bin_accuracies.append(0)
            bin_confidences.append(bin_centers[i])
            bin_counts.append(0)
    
    # Plot reliability diagram
    bars = axes[1, 0].bar(range(n_bins), bin_accuracies, alpha=0.7, 
                         color=['red' if count == 0 else 'blue' for count in bin_counts])
    line = axes[1, 0].plot(range(n_bins), bin_confidences, 'ro-', label='Mean Uncertainty', 
                          markersize=8, linewidth=2)
    axes[1, 0].set_xlabel('Uncertainty Bins', fontsize=16)
    axes[1, 0].set_ylabel('Mean Absolute Error', fontsize=16)
    axes[1, 0].tick_params(axis='both', which='major', labelsize=14)
    axes[1, 0].legend(fontsize=14)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add bin count labels
    for i, count in enumerate(bin_counts):
        axes[1, 0].text(i, max(bin_accuracies) * 0.1, f'n={count}', 
                        ha='center', va='bottom', fontsize=12)
    
    # 4. Temporal uncertainty dynamics (only for seq2seq mode with temporal data)
    if has_temporal:
        seq_len = predictions.shape[1]
        uncertainty_over_time = []
        error_over_time = []
        
        for t in range(seq_len):
            if masks is not None:
                valid_at_t = masks[:, t, 0].bool()
                if valid_at_t.sum() > 0:
                    uncertainty_t = uncertainty[:, t, 0][valid_at_t].mean().item()
                    error_t = torch.abs(predictions[:, t, 0][valid_at_t] - 
                                      ground_truth[:, t, 0][valid_at_t]).mean().item()
                    uncertainty_over_time.append(uncertainty_t)
                    error_over_time.append(error_t)
                else:
                    uncertainty_over_time.append(np.nan)
                    error_over_time.append(np.nan)
            else:
                uncertainty_t = uncertainty[:, t, 0].mean().item()
                error_t = torch.abs(predictions[:, t, 0] - ground_truth[:, t, 0]).mean().item()
                uncertainty_over_time.append(uncertainty_t)
                error_over_time.append(error_t)
        
        time_steps = range(len(uncertainty_over_time))
        ax_twin = axes[1, 1]
        
        color1 = 'tab:blue'
        ax_twin.set_xlabel('Time Step', fontsize=16)
        ax_twin.set_ylabel('Mean Uncertainty', color=color1, fontsize=16)
        line1 = ax_twin.plot(time_steps, uncertainty_over_time, color=color1, marker='o', 
                            label='Uncertainty', markersize=6, linewidth=2)
        ax_twin.tick_params(axis='y', labelcolor=color1, labelsize=14)
        ax_twin.tick_params(axis='x', labelsize=14)
        
        ax2 = ax_twin.twinx()
        color2 = 'tab:red'
        ax2.set_ylabel('Mean Absolute Error', color=color2, fontsize=16)
        line2 = ax2.plot(time_steps, error_over_time, color=color2, marker='s', 
                        label='Error', markersize=6, linewidth=2)
        ax2.tick_params(axis='y', labelcolor=color2, labelsize=14)
        
        # Add combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax_twin.legend(lines, labels, loc='upper left', fontsize=14)
        
    else:
        # For seq2one mode, hide the temporal subplot
        axes[1, 1].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "uncertainty_calibration_analysis.pdf"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Reset font size to default
    plt.rcParams.update({'font.size': plt.rcParamsDefault['font.size']})
    
    # Expected Calibration Error (ECE)
    ece = 0
    total_samples = len(valid_uncertainty)
    for i in range(n_bins):
        mask = (valid_uncertainty >= bin_boundaries[i]) & (valid_uncertainty < bin_boundaries[i + 1])
        if i == n_bins - 1:  # Include the last boundary in the last bin
            mask = (valid_uncertainty >= bin_boundaries[i]) & (valid_uncertainty <= bin_boundaries[i + 1])
        
        if np.sum(mask) > 0:
            bin_accuracy = np.mean(errors[mask])
            bin_confidence = np.mean(valid_uncertainty[mask])
            bin_weight = np.sum(mask) / total_samples
            ece += bin_weight * abs(bin_accuracy - bin_confidence)
    
    # Print calibration metrics
    mode_str = "Seq2Seq" if seq2seq else "Seq2One"
    print(f"\nUncertainty Calibration Analysis ({mode_str}):")
    print(f"Correlation between uncertainty and error: {correlation:.4f}")
    print(f"Mean uncertainty: {np.mean(valid_uncertainty):.4f}")
    print(f"Std uncertainty: {np.std(valid_uncertainty):.4f}")
    print(f"Mean error: {np.mean(errors):.4f}")
    print(f"Expected Calibration Error (ECE): {ece:.4f}")


def plot_uncertainty_vs_error_correlation(test_results, run_dir):
    """
    Plot uncertainty vs error correlation analysis.
    
    Args:
        test_results: Dictionary containing test results
        run_dir: Directory to save the plot
    """
    if "test_predictions" not in test_results:
        print("No test predictions available for correlation analysis")
        return
    
    # Extract predictions, ground truth and uncertainty
    predictions = test_results["test_predictions"].view(-1)
    ground_truth = test_results["test_ground_truth"].view(-1)
    uncertainty = test_results["test_uncertainty"].view(-1)

    # Calculate error
    error = torch.abs(predictions - ground_truth).cpu().numpy()
    uncertainty_values = uncertainty.cpu().numpy()

    # Create plot
    plt.figure(figsize=(10, 6))
    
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
    plt.close()
    
    return corr


def plot_training_metrics(history, run_dir):
    """
    Plot training and validation metrics over epochs.
    
    Args:
        history: Training history dictionary
        run_dir: Directory to save plots
    """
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
    plt.close()


def plot_final_prediction_metrics(history, run_dir):
    """
    Plot final prediction metrics over epochs.
    
    Args:
        history: Training history dictionary
        run_dir: Directory to save plots
    """
    train_color = '#1f77b4'  # Dark blue
    val_color = '#ff7f0e'    # Dark orange
    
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
    plt.close()


def plot_learning_rate_schedule(history, run_dir):
    """
    Plot learning rate schedule over epochs.
    
    Args:
        history: Training history dictionary
        run_dir: Directory to save plots
    """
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
        plt.close()