import os
import numpy as np
import json
import pandas as pd
import torch
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from models.ablation_models import AblationLSTMSeq2Seq
from preprocessing.SequenceTextualEDAICDataset import get_sequence_dataloader
from utils.config import BayesianLSTMConfig
from prob_lstm import train_probabilistic_lstm, evaluate_probabilistic_lstm, set_seed, _point_metrics, pad_tensors_to_max_length
from utils.early_stopping import EarlyStopping

def run_ablation_studies(base_config=None, output_dir="ablation_results", 
                         nll_alpha=1.0, nll_beta=1.0, nll_gamma=2.0):
    """
    Run a series of ablation studies to evaluate component contributions.
    
    Args:
        base_config: Configuration to use as base (optional, will create default if None)
        output_dir: Directory to save results
        nll_alpha: Weight for NLL constant term
        nll_beta: Weight for NLL uncertainty term
        nll_gamma: Weight for NLL error term
    
    Returns:
        Dictionary containing results from all ablation studies
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Create or use provided config
    if base_config is None:
        cfg = BayesianLSTMConfig()
    else:
        cfg = base_config
    
    # Define the ablation studies to run
    ablation_configs = [
        {"name": "Full_Model", "use_attention": True, "use_residual": True, "use_variance": True},
        {"name": "No_Attention", "use_attention": False, "use_residual": True, "use_variance": True},
        {"name": "No_Residual", "use_attention": True, "use_residual": False, "use_variance": True},
        {"name": "No_Variance", "use_attention": True, "use_residual": True, "use_variance": False},
    ]
    
    # Store results for each configuration
    results = {}
    
    # Set random seed for reproducibility
    base_seed = cfg.seed
    
    # Get data loaders first (reused for all experiments)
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
    
    # Run experiments for each configuration
    for config in ablation_configs:
        print(f"\n{'='*80}")
        print(f"Running ablation study for: {config['name']}")
        print(f"{'='*80}")
        
        # Set a new seed for each experiment to ensure fair comparison
        experiment_seed = base_seed + ablation_configs.index(config)
        set_seed(experiment_seed)
        
        # Create experiment directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(output_dir, f"{config['name']}_{timestamp}")
        os.makedirs(exp_dir, exist_ok=True)
        
        # Create model with specific ablation configuration
        model = AblationLSTMSeq2Seq(
            embed_dim=embed_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            bidirectional=cfg.bidirectional,
            num_outputs=cfg.label_dim,
            dropout=cfg.dropout,
            fixed_uncertainty_budget=cfg.fixed_uncertainty_budget,
            distribution_type=cfg.distribution_type,
            use_attention=config["use_attention"],
            use_residual=config["use_residual"],
            use_variance=config["use_variance"]
        )
        
        # Adjust training parameters if needed (e.g., No_Variance should use MSE loss)
        if not config["use_variance"]:
            train_loss = "mse"
        else:
            train_loss = cfg.loss_type
        
        # Train the model with explicit NLL parameters
        if not config["use_variance"]:
            history = train_deterministic_model(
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
                lr_pct_start=cfg.lr_pct_start
            )
        else:
            # Probabilistic training for models with variance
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
                loss_type=cfg.loss_type if config["use_variance"] else "mse",
                distribution_type=cfg.distribution_type if config["use_variance"] else "gaussian",
                nll_alpha=nll_alpha,
                nll_beta=nll_beta,
                nll_gamma=nll_gamma
            )
        
        # Save model and metrics
        torch.save(model.state_dict(), os.path.join(exp_dir, "model.pth"))
        
        # Filter out non-metric attributes before saving to CSV
        metric_keys = [key for key in history.keys() if isinstance(history[key], list)]
        metrics_df = pd.DataFrame({key: history[key] for key in metric_keys})
        metrics_df.to_csv(os.path.join(exp_dir, "metrics.csv"), index=False)
        
        # Save the config
        experiment_config = cfg.__dict__ if hasattr(cfg, '__dict__') else cfg.to_dict()
        experiment_config.update(config)
        experiment_config["seed"] = experiment_seed
        experiment_config["nll_alpha"] = nll_alpha
        experiment_config["nll_beta"] = nll_beta
        experiment_config["nll_gamma"] = nll_gamma
        
        with open(os.path.join(exp_dir, "config.json"), "w") as f:
            json.dump(experiment_config, f, indent=4, default=str)
        
        # Evaluate on test set
        print(f"\nEvaluating {config['name']} on test set...")
        
        # Handle evaluation for deterministic model separately
        if not config["use_variance"]:
            # For deterministic model, we can't use the probabilistic evaluation
            # Instead, use a simple MSE/MAE evaluation
            test_results = evaluate_deterministic_model(model, test_dl, cfg.transform_targets)
        else:
            test_results = evaluate_probabilistic_lstm(
                model=model,
                test_dataloader=test_dl,
                transform_targets=cfg.transform_targets,
                distribution_type=cfg.distribution_type
            )
        
        # Save test metrics - keep all metrics in the saved data
        test_metrics = {
            "test_mae": test_results["test_mae"],
            "test_rmse": test_results["test_rmse"],
            "final_test_mae": test_results["final_test_mae"],
            "final_test_rmse": test_results["final_test_rmse"],
        }

        # Add NLL if available (not for deterministic model)
        if "test_nll" in test_results:
            test_metrics["test_nll"] = test_results["test_nll"]
            
        test_df = pd.DataFrame([test_metrics])
        test_df.to_csv(os.path.join(exp_dir, "test_metrics.csv"), index=False)

        # But filter the metrics for plotting
        plot_metrics = ["test_mae", "test_rmse"]
        if "test_nll" in test_metrics:
            plot_metrics.append("test_nll")
        
        # Store results
        results[config["name"]] = {
            "history": history,
            "test_metrics": test_metrics,
            "config": config,
            "exp_dir": exp_dir
        }
        
        # Plot learning curves
        plot_learning_curves(history, exp_dir, config["name"])
    
    # Generate comparison report
    generate_comparison_report(results, output_dir)
    
    return results

def evaluate_deterministic_model(model, test_dataloader, transform_targets=False):
    """
    Simplified evaluation for deterministic models (no uncertainty).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    test_mae = test_rmse = 0.0
    final_pred_test_maes = []
    final_pred_test_rmses = []
    
    with torch.no_grad():
        for batch_test_ids, X, Y, attention_masks in test_dataloader:
            X, Y, attention_masks = X.to(device), Y.to(device), attention_masks.to(device)

            # Squeeze Y dimensions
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
            
            # Forward pass (returns only mean, None for std)
            mean, _ = model(X, attention_mask=attention_masks)
            mean = mean.squeeze(-1)
            
            # Transform back to original scale if needed
            if transform_targets:
                preds = torch.expm1(mean)
            else:
                preds = mean
            
            # Calculate metrics with masking
            from prob_lstm import _point_metrics
            mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(preds, Y_orig, mask)
            test_mae += mae
            test_rmse += rmse
            final_pred_test_maes.append(final_pred_mae)
            final_pred_test_rmses.append(final_pred_rmse)
    
    # Calculate average metrics
    steps = len(test_dataloader)
    avg_mae = test_mae / steps
    avg_rmse = test_rmse / steps
    
    final_mae = np.mean(final_pred_test_maes) if final_pred_test_maes else 0
    final_rmse = np.mean(final_pred_test_rmses) if final_pred_test_rmses else 0
    
    # Return results with the same structure as probabilistic evaluation
    results = {
        "test_mae": avg_mae,
        "test_rmse": avg_rmse,
        "final_test_mae": final_mae,
        "final_test_rmse": final_rmse
    }
    
    print(f"Test evaluation: MAE {avg_mae:.4f} | RMSE {avg_rmse:.4f} | "
          f"Final MAE {final_mae:.4f} | Final RMSE {final_rmse:.4f}")
    
    return results

# Add a custom training function for deterministic models
def train_deterministic_model(model, train_dataloader, val_dataloader=None, 
                       epochs=100, lr=1e-3, patience=15, transform_targets=False,
                       scheduler_type="cosine", min_lr=1e-5, lr_patience=5, 
                       lr_factor=0.5, lr_step_size=15, lr_gamma=0.1, 
                       lr_warmup_epochs=5, lr_pct_start=0.3):
    """
    Trains a deterministic model (no uncertainty) using MSE loss.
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
    elif scheduler_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=lr_step_size, gamma=lr_gamma
        )
    else:
        scheduler = None
    
    # History dictionary
    history = {k: [] for k in ["train_mae", "train_rmse", "val_mae", "val_rmse", 
                              "final_train_mae", "final_train_rmse", "final_val_mae", 
                              "final_val_rmse", "learning_rate", "train_mse", "val_mse"]}
    history["transform_targets"] = transform_targets
    history["loss_type"] = "mse"  # Always MSE for deterministic model
    
    # Training loop
    for epoch in tqdm(range(epochs), desc="Epochs"):
        model.train()
        train_mae = train_rmse = train_mse = 0.0
        final_pred_maes = []
        final_pred_rmses = []
        
        for batch_sample_ids, X, Y, attention_mask in train_dataloader:
            X, Y, attention_mask = X.to(device), Y.to(device), attention_mask.to(device)
            
            # Preprocess data
            mask = attention_mask
            Y = Y.squeeze(-1)
            
            if transform_targets:
                Y_orig = Y.clone()
                Y = torch.where(mask.bool(), torch.log1p(Y), Y)
            else:
                Y_orig = Y
                
            # Forward pass - deterministic
            optimizer.zero_grad()
            mean, _ = model(X, attention_mask=attention_mask)
            mean = mean.squeeze(-1)
            
            # Calculate loss on valid values only
            valid_mean = mean[mask]
            valid_Y = Y[mask]
            loss = (valid_mean - valid_Y).pow(2).mean()
            
            # Backpropagation
            loss.backward()
            optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                if transform_targets:
                    preds = torch.expm1(mean)
                else:
                    preds = mean
                    
                mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(preds, Y_orig, mask)
                train_mae += mae
                train_mse += (rmse ** 2)
                train_rmse += rmse
                final_pred_maes.append(final_pred_mae)
                final_pred_rmses.append(final_pred_rmse)
        
        # Calculate average metrics
        steps = len(train_dataloader)
        history["train_mse"].append(train_mse / steps)
        history["train_mae"].append(train_mae / steps)
        history["train_rmse"].append(train_rmse / steps)
        history["final_train_mae"].append(np.mean(final_pred_maes) if final_pred_maes else 0)
        history["final_train_rmse"].append(np.mean(final_pred_rmses) if final_pred_rmses else 0)
        
        # Store current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        history["learning_rate"].append(current_lr)
        
        # Validation loop
        if val_dataloader:
            # ... validation logic similar to training but in eval mode ...
            # (similar structure to the training loop but for validation)
            model.eval()
            val_mae = val_rmse = val_mse = 0.0
            final_val_maes = []
            final_val_rmses = []
            
            with torch.no_grad():
                for batch_val_ids, Xv, Yv, attention_mask_v in val_dataloader:
                    Xv, Yv, attention_mask_v = Xv.to(device), Yv.to(device), attention_mask_v.to(device)
                    
                    # Create mask and process targets
                    mask_v = attention_mask_v
                    Yv = Yv.squeeze(-1)
                    
                    if transform_targets:
                        Yv_orig = Yv.clone()
                        Yv = torch.where(mask_v.bool(), torch.log1p(Yv), Yv)
                    else:
                        Yv_orig = Yv
                    
                    # Get predictions 
                    mean, _ = model(Xv, attention_mask=attention_mask_v)
                    mean = mean.squeeze(-1)
                    
                    # Transform back to original scale if needed
                    if transform_targets:
                        preds = torch.expm1(mean)
                    else:
                        preds = mean
                        
                    # Calculate metrics
                    mae, rmse, final_pred_mae, final_pred_rmse = _point_metrics(preds, Yv_orig, mask_v)
                    val_mae += mae
                    val_mse += (rmse ** 2)
                    val_rmse += rmse
                    final_val_maes.append(final_pred_mae)
                    final_val_rmses.append(final_pred_rmse)
            
            # Calculate average validation metrics
            val_steps = len(val_dataloader)
            val_mse_avg = val_mse / val_steps
            val_mae_avg = val_mae / val_steps
            val_rmse_avg = val_rmse / val_steps
            final_val_mae_avg = np.mean(final_val_maes) if final_val_maes else 0
            final_val_rmse_avg = np.mean(final_val_rmses) if final_val_rmses else 0
            
            # Save validation metrics
            history["val_mse"].append(val_mse_avg)
            history["val_mae"].append(val_mae_avg)
            history["val_rmse"].append(val_rmse_avg)
            history["final_val_mae"].append(final_val_mae_avg)
            history["final_val_rmse"].append(final_val_rmse_avg)
            
            # Early stopping with MAE
            early_stop_metric = val_mae_avg
            current_metrics = {
                "epoch": epoch,
                "val_mse": val_mse_avg,
                "val_mae": val_mae_avg,
                "val_rmse": val_rmse_avg,
                "final_val_mae": final_val_mae_avg,
                "final_val_rmse": final_val_rmse_avg,
                "train_mse": history["train_mse"][-1],
                "train_mae": history["train_mae"][-1],
                "train_rmse": history["train_rmse"][-1],
                "final_train_mae": history["final_train_mae"][-1],
                "final_train_rmse": history["final_train_rmse"][-1],
                "learning_rate": current_lr
            }
            early_stopper.step(early_stop_metric, model, metrics=current_metrics)
            if early_stopper.early_stop:
                print(f"Early stopping triggered at epoch {epoch}.")
                break
                
            # Update learning rate scheduler
            if scheduler_type == "plateau":
                scheduler.step(val_mae_avg)
            elif scheduler_type in ["cosine", "step"] and scheduler is not None:
                scheduler.step()
                
            # Print progress
            print(f"Ep {epoch+1}/{epochs} | LR {current_lr:.6f} | "
                  f"Train MSE {history['train_mse'][-1]:.3f} | "
                  f"Train MAE {history['train_mae'][-1]:.3f} | "
                  f"Train RMSE {history['train_rmse'][-1]:.3f} | "
                  f"Final Train MAE {history['final_train_mae'][-1]:.3f} | "
                  f"Val MSE {val_mse_avg:.3f} | "
                  f"Val MAE {val_mae_avg:.3f} | "
                  f"Val RMSE {val_rmse_avg:.3f} | "
                  f"Final Val MAE {final_val_mae_avg:.3f}")
        else:
            # Update scheduler and print if no validation
            if scheduler_type in ["cosine", "step"] and scheduler is not None:
                scheduler.step()
            print(f"Ep {epoch+1}/{epochs} | LR {current_lr:.6f} | "
                  f"Train MSE {history['train_mse'][-1]:.3f} | "
                  f"Train MAE {history['train_mae'][-1]:.3f} | "
                  f"Train RMSE {history['train_rmse'][-1]:.3f} | "
                  f"Final Train MAE {history['final_train_mae'][-1]:.3f}")
    
    # Restore best weights
    early_stopper.restore_best_weights(model)
    best_metrics = early_stopper.get_best_metrics()
    if best_metrics:
        history["best_metrics"] = best_metrics
    
    return history

def set_publication_style():
    """Set matplotlib parameters for publication-quality figures."""
    plt.style.use('seaborn-v0_8-paper')
    
    # Publication-ready parameters without font family specification
    mpl.rcParams.update({
        # Remove the problematic font specifications
        # 'font.family': 'serif',
        # 'font.serif': ['Times New Roman', 'Palatino', 'Computer Modern Roman'],
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 11,
        'axes.labelweight': 'normal',
        'axes.titleweight': 'bold',
        'axes.titlepad': 10,
        'axes.linewidth': 0.8,
        'grid.linewidth': 0.6,
        'lines.linewidth': 1.5,
        'lines.markersize': 4,
        'legend.fontsize': 9,
        'legend.frameon': False,
        'legend.handlelength': 2.0,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05
    })
    
    # Define a colorblind-friendly palette (based on ColorBrewer)
    return {
        'main_blue': '#1f77b4',      # Blue for full model/primary data
        'main_orange': '#ff7f0e',    # Orange for ablations/comparison
        'accent_green': '#2ca02c',   # Green for additional metrics
        'accent_red': '#d62728',     # Red for highlighting
        'accent_purple': '#9467bd',  # Purple for additional metrics
        'neutral_gray': '#7f7f7f',   # Gray for grid/secondary elements
        'light_blue': '#c6dbef',     # Light blue for backgrounds
        'light_orange': '#ffdb9d'    # Light orange for backgrounds
    }

def plot_learning_curves(history, exp_dir, title_prefix):
    """Plot publication-quality learning curves."""
    # Set publication styling
    colors = set_publication_style()
    
    # Create a new figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    
    # Common parameters
    train_kw = dict(
        marker='o', 
        color=colors['main_blue'], 
        markersize=3, 
        label="Train", 
        alpha=0.9,
        markerfacecolor='white',
        markeredgewidth=1,
        linestyle='-'
    )
    val_kw = dict(
        marker='s', 
        color=colors['main_orange'], 
        markersize=3, 
        label="Validation", 
        alpha=0.9,
        markerfacecolor='white',
        markeredgewidth=1,
        linestyle='--'
    )
    
    # Plot MAE
    axes[0].plot(history["train_mae"], **train_kw)
    if "val_mae" in history and history["val_mae"]:
        axes[0].plot(history["val_mae"], **val_kw)
    axes[0].set_title("Mean Absolute Error")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("MAE")
    axes[0].grid(True, alpha=0.15, linestyle='--')
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))

    # Plot RMSE
    axes[1].plot(history["train_rmse"], **train_kw)
    if "val_rmse" in history and history["val_rmse"]:
        axes[1].plot(history["val_rmse"], **val_kw)
    axes[1].set_title("Root Mean Squared Error")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("RMSE")
    axes[1].grid(True, alpha=0.15, linestyle='--')
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5))

    # Plot NLL if available, otherwise learning rate
    if "train_nll" in history and history["train_nll"]:
        axes[2].plot(history["train_nll"], **train_kw)
        if "val_nll" in history and history["val_nll"]:
            axes[2].plot(history["val_nll"], **val_kw)
        axes[2].set_title("Negative Log Likelihood")
        axes[2].set_xlabel("Epochs")
        axes[2].set_ylabel("NLL")
    elif "learning_rate" in history and history["learning_rate"]:
        lr_kw = dict(
            marker=None,
            color=colors['accent_green'],
            linestyle='-',
            alpha=0.9
        )
        axes[2].plot(history["learning_rate"], **lr_kw)
        axes[2].set_title("Learning Rate Schedule")
        axes[2].set_xlabel("Epochs")
        axes[2].set_ylabel("Learning Rate")
    else:
        axes[2].set_visible(False)
    
    axes[2].grid(True, alpha=0.15, linestyle='--')
    axes[2].yaxis.set_major_locator(MaxNLocator(nbins=5))
    
    # Add model type as subtitle
    fig.suptitle(f"Model: {title_prefix}", fontweight='bold')
    
    # Add legend only to the first plot with visible handles
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, ncol=1, loc='best')
            break

    plt.tight_layout()
    
    # Save both PDF (for publication) and PNG (for presentations)
    plt.savefig(os.path.join(exp_dir, "learning_curves.pdf"), dpi=300)
    plt.savefig(os.path.join(exp_dir, "learning_curves.png"), dpi=300)
    plt.close()

def generate_comparison_report(results, output_dir):
    """Generate publication-quality comparative report of ablation studies."""
    # Set publication styling
    colors = set_publication_style()
    
    # Extract test metrics for comparison - EXCLUDE final_test metrics
    metrics = ["test_mae", "test_rmse"]  # Removed final_test_mae and final_test_rmse
    
    # Only include NLL if ALL models have it
    has_nll_all = all("test_nll" in results[model_name]["test_metrics"] 
                      for model_name in results)
    
    # Add NLL only if all probabilistic models
    if has_nll_all:
        metrics.append("test_nll")
        
    # Create comparison data dictionary, skipping missing metrics
    comparison_data = {}
    for model_name in results:
        model_metrics = {}
        for metric in metrics:
            if metric in results[model_name]["test_metrics"]:
                model_metrics[metric] = results[model_name]["test_metrics"][metric]
        comparison_data[model_name] = model_metrics
    
    # Convert to DataFrame for easier plotting
    comparison_df = pd.DataFrame.from_dict(comparison_data, orient='index')
    
    # Save comparison data but include ALL metrics in CSV (for reference)
    full_metrics_df = pd.DataFrame({
        model_name: {
            metric: results[model_name]["test_metrics"].get(metric, np.nan) 
            for metric in ["test_mae", "test_rmse", "final_test_mae", "final_test_rmse", "test_nll"]
        } for model_name in results
    }).T
    
    full_metrics_df.to_csv(os.path.join(output_dir, "ablation_comparison_all_metrics.csv"))
    comparison_df.to_csv(os.path.join(output_dir, "ablation_comparison.csv"))
    
    # Plot comparison bar charts - one plot per metric for better readability
    n_metrics = len(metrics)
    n_cols = 2
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 7))
    axes = axes.flatten()
        
    # Plot each metric
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Sort model names for consistent ordering (Full_Model first)
        model_names = sorted(results.keys(), key=lambda x: (0 if x == "Full_Model" else 1, x))
        
        # Extract values for this metric
        metric_values = [results[model]["test_metrics"].get(metric, 0) for model in model_names]
        
        # Create bar plot
        bars = ax.bar(model_names, metric_values, width=0.6, alpha=0.85)
        
        # Color the bars
        for j, bar in enumerate(bars):
            bar.set_color(colors['main_blue'] if model_names[j] == "Full_Model" else colors['main_orange'])
            # Add light edge
            bar.set_edgecolor('black')
            bar.set_linewidth(0.5)
        
        # Format title and labels
        metric_display = {
            "test_mae": "Test MAE",
            "test_rmse": "Test RMSE",
            "final_test_mae": "Final MAE",
            "final_test_rmse": "Final RMSE",
            "test_nll": "Test NLL"
        }.get(metric, metric)
        
        ax.set_title(metric_display)
        ax.set_ylabel("Score")
        y_max = max(metric_values)
        ax.set_ylim(bottom=0, top=y_max * 1.15 if y_max > 0 else 1)
        
        # Add values on top of bars
        for j, v in enumerate(metric_values):
            ax.text(j, v + (max(metric_values) * 0.02), f"{v:.3f}", 
                   ha='center', va='bottom', fontsize=9, fontweight='normal')
        
        # Set x-ticks and rotate labels
        ax.set_xticks(range(len(model_names)))
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.grid(True, axis='y', alpha=0.15, linestyle='--')
    
    # Hide unused subplots
    for i in range(len(metrics), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle("Ablation Study Results", fontweight='bold')
    plt.tight_layout()
    
    # Save as PDF and PNG
    plt.savefig(os.path.join(output_dir, "ablation_comparison.pdf"), dpi=300)
    plt.savefig(os.path.join(output_dir, "ablation_comparison.png"), dpi=300)
    plt.close()
    
    # Handle relative performance analysis if Full_Model exists
    if "Full_Model" in comparison_df.index:
        # Create a more detailed table with relative performance
        full_model_metrics = comparison_df.loc["Full_Model"]
        relative_df = comparison_df.copy()
        
        # Calculate relative changes ONLY for metrics that exist in both models
        for metric in metrics:
            if metric in full_model_metrics:
                baseline = full_model_metrics[metric]
                # Calculate percentage change from baseline (higher is worse for error metrics)
                # Only for rows and columns that have the metric
                for idx in relative_df.index:
                    if metric in relative_df.columns and not pd.isna(relative_df.loc[idx, metric]):
                        relative_df.loc[idx, f"{metric}_change"] = ((relative_df.loc[idx, metric] - baseline) / baseline) * 100
                    else:
                        # Mark as NaN rather than empty to avoid confusion
                        relative_df.loc[idx, f"{metric}_change"] = np.nan
                        
        # Save detailed comparison
        relative_df.to_csv(os.path.join(output_dir, "ablation_relative_comparison.csv"))
        
        # Create a publication-quality heatmap of relative changes
        plt.figure(figsize=(8, 4 + 0.4 * (len(relative_df) - 1)))
        
        # Extract just the change columns
        change_columns = [col for col in relative_df.columns if col.endswith('_change')]
        change_df = relative_df[change_columns].copy()
        change_df = change_df.loc[[idx for idx in change_df.index if idx != "Full_Model"]]  # Remove full model from heatmap
        
        # Skip if no data to show
        if not change_df.empty and not change_df.columns.empty:
            # Rename columns for better display
            change_df.columns = [col.replace('_change', '').replace('test_', '').replace('final_', 'Final ').upper() for col in change_columns]
            
            # Create heatmap with custom diverging colormap
            cmap = sns.diverging_palette(240, 10, as_cmap=True)  # Blue to red
            
            # Create heatmap
            ax = sns.heatmap(
                change_df, 
                annot=True,
                cmap=cmap,
                center=0,
                fmt=".1f", 
                linewidths=0.5,
                cbar_kws={'label': '% Change', 'shrink': 0.8},
                annot_kws={"size": 10}
            )
            
            # Set title and labels
            plt.title('Impact of Component Ablation', fontweight='bold', pad=15)
            plt.tight_layout()
            
            # Save figures
            plt.savefig(os.path.join(output_dir, "ablation_heatmap.pdf"), dpi=300)
            plt.savefig(os.path.join(output_dir, "ablation_heatmap.png"), dpi=300)
            plt.close()
            
            # Print summary
            print("\n" + "="*80)
            print("ABLATION STUDY SUMMARY")
            print("="*80)
            print(comparison_df)
            print("\nRelative Performance Impact (% change from Full Model):")
            print(change_df)
            print("="*80)
            
    # Create a combined comparison figure for the paper
    create_publication_figure(results, metrics, output_dir)
    
def create_publication_figure(results, metrics, output_dir):
    """Create a single publication-ready figure combining key results for the paper."""
    colors = set_publication_style()
    
    # Focus on most important metrics for the paper: MAE and RMSE
    key_metrics = ["test_mae", "test_rmse"]
    key_metrics = [m for m in key_metrics if m in metrics]
    
    # Create figure with subplots: bar chart and heatmap
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={'width_ratios': [1, 1.2]})
    
    # 1. Create bar plot on the left
    ax1 = axes[0]
    
    # Sort model names for consistent ordering (Full_Model first)
    model_names = sorted(results.keys(), key=lambda x: (0 if x == "Full_Model" else 1, x))
    
    # Get x positions for grouped bars
    x = np.arange(len(model_names))
    width = 0.35  # width of bars
    
    # Create grouped bars for MAE and RMSE
    for i, metric in enumerate(key_metrics):
        metric_values = [results[model]["test_metrics"].get(metric, 0) for model in model_names]
        offset = width * (i - 0.5 * (len(key_metrics) - 1))
        bars = ax1.bar(x + offset, metric_values, width, 
                      label=metric.replace('test_', '').upper(),
                      color=colors['main_blue'] if i == 0 else colors['main_orange'],
                      alpha=0.85, edgecolor='black', linewidth=0.5)
        
        # Add values on top of bars
        for j, v in enumerate(metric_values):
            ax1.text(x[j] + offset, v + 0.03, f"{v:.2f}", 
                    ha='center', va='bottom', fontsize=8)
    
    # Set labels and title
    ax1.set_title('Model Performance', fontweight='bold')
    ax1.set_ylabel('Error')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=45, ha='right')
    ax1.legend(loc='upper left', frameon=False)
    ax1.grid(axis='y', alpha=0.15, linestyle='--')
    
    # 2. Create heatmap on the right if Full_Model exists
    ax2 = axes[1]
    
    # Create a DataFrame for easier plotting
    comparison_data = {model_name: {metric: results[model_name]["test_metrics"].get(metric, 0)
                                   for metric in metrics}
                       for model_name in results}
    comparison_df = pd.DataFrame.from_dict(comparison_data, orient='index')
    
    if "Full_Model" in comparison_df.index:
        # Calculate relative changes
        full_model_metrics = comparison_df.loc["Full_Model"]
        relative_df = comparison_df.copy()
        
        for metric in metrics:
            baseline = full_model_metrics[metric]
            relative_df[f"{metric}_rel"] = ((comparison_df[metric] - baseline) / baseline) * 100
        
        # Extract just relative columns
        rel_cols = [col for col in relative_df.columns if col.endswith('_rel')]
        change_df = relative_df[rel_cols].copy()
        change_df = change_df.loc[[idx for idx in change_df.index if idx != "Full_Model"]]
        
        # Rename columns
        change_df.columns = [col.replace('_rel', '').replace('test_', '').replace('final_', 'Final ').upper() for col in rel_cols]
        
        # Skip if no data to show
        if not change_df.empty and not change_df.columns.empty:
            # Create heatmap
            cmap = sns.diverging_palette(240, 10, as_cmap=True)
            sns.heatmap(
                change_df, 
                ax=ax2,
                annot=True,
                cmap=cmap,
                center=0,
                fmt=".1f", 
                linewidths=0.5,
                cbar_kws={'label': '% Change', 'shrink': 0.8},
                annot_kws={"size": 9}
            )
            ax2.set_title('Component Contribution (% Change)', fontweight='bold')
            ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
    else:
        # No Full_Model for comparison
        ax2.text(0.5, 0.5, "No Full Model in results\nfor relative comparison", 
                ha='center', va='center', fontsize=10)
        ax2.set_axis_off()
    
    plt.tight_layout()
    
    # Save as high-quality PDF and PNG for the paper
    plt.savefig(os.path.join(output_dir, "paper_figure.pdf"), dpi=300)
    plt.savefig(os.path.join(output_dir, "paper_figure.png"), dpi=300)
    plt.close()
    
if __name__ == "__main__":
    """
    Main function to run ablation studies with proper configuration.
    """
    # Get configuration
    cfg = BayesianLSTMConfig()
    
    # Reduce epochs for faster ablation studies
    cfg.num_epochs = 50
    
    # Create output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"ablation_runs/ablation_results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save base configuration
    with open(os.path.join(output_dir, "base_config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=4)
    
    # Run the ablation studies with explicit NLL parameters
    results = run_ablation_studies(
        base_config=cfg, 
        output_dir=output_dir,
        # Explicitly pass NLL parameters
        nll_alpha=cfg.nll_alpha if hasattr(cfg, 'nll_alpha') else 1.0,
        nll_beta=cfg.nll_beta if hasattr(cfg, 'nll_beta') else 1.0,
        nll_gamma=cfg.nll_gamma if hasattr(cfg, 'nll_gamma') else 2.0
    )
    
    # Print overall conclusions
    print("\n" + "="*80)
    print("ABLATION STUDY COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_dir}")
    
    # Calculate average percentage changes across all metrics
    for model_name, model_results in results.items():
        if model_name != "Full_Model":
            metrics = ["test_mae", "test_rmse", "final_test_mae", "final_test_rmse"]
            changes = []
            
            for metric in metrics:
                if metric in model_results["test_metrics"] and metric in results["Full_Model"]["test_metrics"]:
                    baseline = results["Full_Model"]["test_metrics"][metric]
                    model_value = model_results["test_metrics"][metric]
                    pct_change = ((model_value - baseline) / baseline) * 100
                    changes.append(pct_change)
                    
            avg_change = np.mean(changes) if changes else 0
            print(f"{model_name}: Average performance change: {avg_change:.2f}% compared to Full Model")
    
    # Final summary
    print("\nBest performing model configuration:")
    # Find model with lowest test MAE
    best_model = min(results.keys(), key=lambda x: results[x]["test_metrics"].get("test_mae", float('inf')))
    print(f"→ {best_model} (Test MAE: {results[best_model]['test_metrics'].get('test_mae', 'N/A'):.4f})")
    print("="*80)