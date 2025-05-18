import torch

def _point_metrics(preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor):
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
    # Get indices of valid values
    valid_indices = mask.bool().nonzero(as_tuple=True)
    
    # Only use valid values
    valid_preds = preds[valid_indices]
    valid_targets = targets[valid_indices]
    
    # If no valid elements, return zeros
    if valid_preds.numel() == 0:
        return 0.0, 0.0, 0.0, 0.0
    
    # Calculate metrics directly on valid values
    abs_error = torch.abs(valid_preds - valid_targets)
    squared_error = (valid_preds - valid_targets).pow(2)
    
    # Calculate average metrics
    avg_mae = abs_error.mean().item()
    avg_rmse = torch.sqrt(squared_error.mean()).item()
    
    # Calculate final prediction metrics
    try:
        # Get the final predictions for each sequence
        last_valid_idx = mask.sum(dim=1).long() - 1  # [batch_size]
        print(preds.shape, targets.shape)
        print(last_valid_idx)
        # Gather the final predictions and targets based on the last valid index
        final_preds = preds[torch.arange(preds.size(0)), last_valid_idx]  # [batch_size]
        final_targets = targets[torch.arange(targets.size(0)), last_valid_idx]  # [batch_size]
        
        print(final_preds, final_targets)
        
        # Calculate metrics for final predictions
        final_abs_error = torch.abs(final_preds - final_targets)
        final_squared_error = (final_preds - final_targets).pow(2)
        
        final_pred_mae = final_abs_error.mean().item()
        final_pred_rmse = torch.sqrt(final_squared_error.mean()).item()
    except:
        # If any issues occur with final prediction metrics, return zeros
        final_pred_mae = 0.0
        final_pred_rmse = 0.0

    return avg_mae, avg_rmse, final_pred_mae, final_pred_rmse