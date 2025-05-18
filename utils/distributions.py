import torch
import numpy as np


def create_padding_mask(targets):
    """
    Create a binary mask: 1 for real values, 0 for padding (NaN).
    
    Args:
        targets: Target tensor that may contain NaN values for padding
        
    Returns:
        Binary mask of the same shape as targets (1.0 for real values, 0.0 for padding)
    """
    return (~torch.isnan(targets)).float()


def gaussian_nll(mean, std, targets, mask=None, alpha=1.0, beta=1.0, gamma=1.0):
    """
    Gaussian negative log-likelihood loss with optional masking and term scaling.
    
    Args:
        mean: Predicted mean
        std: Predicted standard deviation
        targets: Target values
        mask: Binary mask (1 for valid values, 0 for padding)
        alpha: Weight for the constant term
        beta: Weight for the uncertainty penalty term (log std)
        gamma: Weight for the prediction error term
        
    Returns:
        Negative log likelihood loss averaged over valid values
    """
    if mask is None:
        # Default mask needed for cases without explicit mask
        mask = create_padding_mask(targets)
    
    # Make sure mask is float type for operations
    mask = mask.float() if isinstance(mask, torch.BoolTensor) else mask
    
    # Ensure mask has same dimensionality as other tensors
    if mask.dim() > mean.dim():
        mask = mask.squeeze(-1)  # Convert from [B,T,1] to [B,T] if necessary
    
    # Get indices of valid (real) values
    valid_indices = mask.bool().nonzero(as_tuple=True)
    
    # Only perform calculations on valid values using direct indexing
    valid_mean = mean[valid_indices]
    valid_std = std[valid_indices]
    valid_targets = targets[valid_indices]
    
    # Calculate element-wise NLL on valid values only with scaling parameters
    element_nll = 0.5 * (alpha * torch.log(2 * torch.tensor(np.pi, device=valid_mean.device)) + 
                         beta * 2 * torch.log(valid_std) + 
                         gamma * ((valid_targets - valid_mean) / valid_std).pow(2))
    
    return element_nll.mean()


def student_t_nll(mean, std, df, targets, mask=None, alpha=1.0, beta=1.0, gamma=1.0):
    """
    Student-t negative log-likelihood loss with optional masking and term scaling.
    
    Args:
        mean: Predicted mean
        std: Predicted standard deviation
        df: Degrees of freedom
        targets: Target values
        mask: Binary mask (1 for valid values, 0 for padding)
        alpha: Weight for the constant term
        beta: Weight for the uncertainty penalty term
        gamma: Weight for the prediction error term
        
    Returns:
        Negative log likelihood loss averaged over valid values
    """
    if mask is None:
        mask = create_padding_mask(targets)
    
    # Make sure mask is float type for operations
    mask = mask.float() if isinstance(mask, torch.BoolTensor) else mask
    
    # Ensure mask has same dimensionality as other tensors
    if mask.dim() > mean.dim():
        mask = mask.squeeze(-1)  # Convert from [B,T,1] to [B,T] if necessary
    
    # Get indices of valid (real) values
    valid_indices = mask.bool().nonzero(as_tuple=True)
    
    # Only perform calculations on valid values using direct indexing
    valid_mean = mean[valid_indices]
    valid_std = std[valid_indices]
    valid_df = df[valid_indices]
    valid_targets = targets[valid_indices]
    
    # Calculate element-wise NLL for Student-t distribution
    v = valid_df
    
    # Calculate the error term
    diff = (valid_targets - valid_mean) / valid_std
    error_term = (v + 1) / 2 * torch.log1p(diff.pow(2) / v)
    
    # Calculate the constant term
    const_term = alpha * (torch.lgamma((v + 1) / 2) - torch.lgamma(v / 2) 
                     - 0.5 * torch.log(torch.tensor(np.pi, device=v.device) * v))
    
    # Log-scale term with beta weight
    log_scale_term = beta * torch.log(valid_std)
    
    # Total NLL (negative because we want negative log-likelihood)
    element_nll = -(const_term - log_scale_term - gamma * error_term)
    
    return element_nll.mean()


class StudentTDistribution:
    """
    Student-t distribution for time series forecasting with optional fixed uncertainty budget.
    When fixed_budget=True, normalizes scale parameters within each sequence to sum to 1.
    """
    def __init__(self, loc, scale, df, mask=None, fixed_budget=False, time_factor=0.5):
        self.loc = loc
        self.df = df
        self.mean = loc
        
        # Apply fixed budget normalization if requested
        if fixed_budget and mask is not None:
            # Extract valid mask - ensure correct dimensions
            valid_mask = mask if mask.dim() == loc.dim() else mask.unsqueeze(-1)
            
            # Create time-based weights that increase with time
            seq_len = scale.size(1)
            time_weights = torch.arange(1, seq_len + 1, device=scale.device).float() ** time_factor
            time_weights = time_weights.unsqueeze(0).unsqueeze(-1).expand_as(scale)
            
            # Apply time weights to scale before normalization
            weighted_scale = scale * time_weights * valid_mask
            
            # Sum scales for each sequence (batch item)
            # Sum across sequence length and features, keeping batch dimension
            scale_sum = weighted_scale.sum(dim=(1, 2), keepdim=True)
            
            # Avoid division by zero
            scale_sum = torch.clamp(scale_sum, min=1e-8)
            
            # Normalize scale to sum to 1 for each sequence, preserving time weighting
            normalized_scale = weighted_scale / scale_sum
            
            # Keep original scale for masked positions
            self.scale = torch.where(valid_mask.bool(), normalized_scale, scale)
        else:
            self.scale = scale
        
    def log_prob(self, value):
        """Compute log probability of value under student-t distribution."""
        # Get indices of valid values (non-NaN)
        valid_mask = ~torch.isnan(value)
        
        if not valid_mask.any():
            return torch.tensor(0.0, device=self.loc.device)
            
        # Extract valid components
        valid_loc = self.loc[valid_mask]
        valid_scale = self.scale[valid_mask]
        valid_df = self.df[valid_mask]
        valid_value = value[valid_mask]
        
        # Implementation of student-t log probability
        # log(p(x)) = log(Γ((v+1)/2)) - log(Γ(v/2)) - 0.5*log(πv) - 0.5*(v+1)*log(1 + (x-μ)²/(vσ²))
        v = valid_df
        
        # Calculate log probability
        diff = (valid_value - valid_loc) / valid_scale
        y = (v + 1) / 2 * torch.log1p(diff.pow(2) / v)
        
        # Constant term approximation
        const_term = torch.lgamma((v + 1) / 2) - torch.lgamma(v / 2) - 0.5 * torch.log(torch.tensor(np.pi, device=v.device) * v) - torch.log(valid_scale)
        
        return (const_term - y).mean()


class GaussianDistribution:
    """
    Gaussian distribution for time series forecasting with optional fixed uncertainty budget.
    When fixed_budget=True, normalizes scale parameters within each sequence to sum to 1.
    """
    def __init__(self, loc, scale, mask=None, fixed_budget=False, time_factor=0.5):
        self.loc = loc
        self.mean = loc
        
        # Apply fixed budget normalization if requested
        if fixed_budget and mask is not None:
            # Extract valid mask - ensure correct dimensions
            valid_mask = mask if mask.dim() == loc.dim() else mask.unsqueeze(-1)
            
            # Create time-based weights that increase with time
            seq_len = scale.size(1)
            time_weights = torch.arange(1, seq_len + 1, device=scale.device).float() ** time_factor
            time_weights = time_weights.unsqueeze(0).unsqueeze(-1).expand_as(scale)
            
            # Apply time weights to scale before normalization
            weighted_scale = scale * time_weights * valid_mask
            
            # Sum scales for each sequence (batch item)
            scale_sum = weighted_scale.sum(dim=(1, 2), keepdim=True)
            
            # Avoid division by zero
            scale_sum = torch.clamp(scale_sum, min=1e-8)
            
            # Normalize scale to sum to 1 for each sequence, preserving time weighting
            normalized_scale = weighted_scale / scale_sum
            
            # Keep original scale for masked positions
            self.scale = torch.where(valid_mask.bool(), normalized_scale, scale)
        else:
            self.scale = scale
        
    def log_prob(self, value):
        """Compute log probability of value under Gaussian distribution."""
        # Get indices of valid values (non-NaN)
        valid_mask = ~torch.isnan(value)
        
        if not valid_mask.any():
            return torch.tensor(0.0, device=self.loc.device)
            
        # Extract valid components
        valid_loc = self.loc[valid_mask]
        valid_scale = self.scale[valid_mask]
        valid_value = value[valid_mask]
        
        # Implementation of Gaussian log probability
        # log(p(x)) = -log(σ√(2π)) - (x-μ)²/(2σ²)
        diff = (valid_value - valid_loc) / valid_scale
        log_prob = -torch.log(valid_scale) - 0.5 * torch.log(torch.tensor(2 * np.pi, device=valid_loc.device)) - 0.5 * diff.pow(2)
        
        return log_prob.mean()