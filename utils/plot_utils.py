import os
import torch
import matplotlib.pyplot as plt

def plot_training_metrics(train_metrics, save_path):
    """
    Plots training metrics including Loss, RMSE, and MAE.

    Args:
        train_metrics (dict): Dictionary containing training and validation metrics.
            Expected keys: 'train_loss', 'val_loss', 'train_rmse', 'val_rmse', 'train_mae', 'val_mae'.
        save_path (str): Path to save the generated plot.
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 15))

    # Plot Loss
    axes[0].plot(train_metrics["train_loss"], label="Train Loss", marker='o', color="blue")
    if train_metrics["val_loss"] is not None:
        axes[0].plot(train_metrics["val_loss"], label="Validation Loss", marker='o', color="orange")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Plot RMSE
    axes[1].plot(train_metrics["train_rmse"], label="Train RMSE", marker='o', color="green")
    if train_metrics["val_rmse"] is not None:
        axes[1].plot(train_metrics["val_rmse"], label="Validation RMSE", marker='o', color="red")
    axes[1].set_title("Root Mean Squared Error (RMSE)")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("RMSE")
    axes[1].legend()
    axes[1].grid(True)

    # Plot MAE
    axes[2].plot(train_metrics["train_mae"], label="Train MAE", marker='o', color="purple")
    if train_metrics["val_mae"] is not None:
        axes[2].plot(train_metrics["val_mae"], label="Validation MAE", marker='o', color="brown")
    axes[2].set_title("Mean Absolute Error (MAE)")
    axes[2].set_xlabel("Epochs")
    axes[2].set_ylabel("MAE")
    axes[2].legend()
    axes[2].grid(True)

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    
def plot_final_predictions(history, run_dir, num_samples=5):
    """
    Plot validation predictions vs ground truth with uncertainty for the final epoch.
    
    Args:
        history: Training history dictionary
        run_dir: Directory to save plots
        num_samples: Number of samples to plot (default: 5)
    """
    # Check if we have validation predictions
    if not history["val_predictions"] or len(history["val_predictions"]) == 0:
        print("No validation predictions available to plot")
        return
    
    # Get data from the final epoch
    final_epoch = len(history["val_predictions"]) - 1
    predictions = history["val_predictions"][final_epoch]
    ground_truth = history["val_ground_truth"][final_epoch]
    uncertainty = history["val_uncertainty"][final_epoch]
    masks = history["val_masks"][final_epoch]
    sample_ids = history["val_sample_ids"][final_epoch]
    
    # Determine how many samples to plot (min of available or requested)
    num_to_plot = min(num_samples, len(sample_ids))
    
    # Create a figure with subplots for each sample
    fig, axes = plt.subplots(num_to_plot, 1, figsize=(12, 3*num_to_plot))
    if num_to_plot == 1:
        axes = [axes]  # Make axes iterable if only one subplot
    
    # Plot each sample
    for i in range(num_to_plot):
        ax = axes[i]
        
        # Get valid timesteps for this sample
        valid_mask = masks[i, :, 0] > 0
        valid_timesteps = torch.arange(masks.shape[1])[valid_mask]
        
        if len(valid_timesteps) == 0:
            ax.text(0.5, 0.5, f"No valid data for {sample_ids[i]}", 
                    ha='center', va='center')
            continue
            
        # Extract valid data points
        valid_pred = predictions[i, valid_mask, 0].cpu().numpy()
        valid_gt = ground_truth[i, valid_mask, 0].cpu().numpy()
        valid_uncert = uncertainty[i, valid_mask, 0].cpu().numpy()
        valid_time = valid_timesteps.cpu().numpy()
        
        # Plot ground truth
        ax.plot(valid_time, valid_gt, '-', color='blue', label='Ground Truth', linewidth=2)
        
        # Plot prediction with error bars showing uncertainty
        ax.errorbar(valid_time, valid_pred, yerr=valid_uncert, fmt='s-', color='orange', 
                label='Prediction', capsize=4, capthick=1, linewidth=1.5, markersize=4, alpha=0.8)
        
        # Add labels and title
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Value')
        ax.set_title(f'Sample: {sample_ids[i]}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add confidence intervals (shaded region)
        upper = valid_pred + valid_uncert
        lower = valid_pred - valid_uncert
        ax.fill_between(valid_time, lower, upper, color='orange', alpha=0.2, 
                        label='Uncertainty (±1σ)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "final_val_predictions.png"))
    # plt.show()  # Uncomment if you want to display the plot
    
    return fig