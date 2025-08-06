import torch
import torch.nn as nn
import torch.nn.functional as F

class ProbabilisticLSTM(nn.Module):
    def __init__(self, embed_dim=384, hidden_dim=50, num_layers=2, bidirectional=True, 
                 num_outputs=1, dropout=0.3, fixed_uncertainty_budget=False,
                 distribution_type="gaussian", uncertainty_conditioning="minimal", seq2seq=True):
        super().__init__()
        self.fixed_uncertainty_budget = fixed_uncertainty_budget
        self.bidirectional = bidirectional
        self.distribution_type = distribution_type.lower()  # "gaussian", "student_t", or "evidential"
        self.uncertainty_conditioning = uncertainty_conditioning
        self.seq2seq = seq2seq
        num_directions = 2 if bidirectional else 1
        self.hidden_size = hidden_dim * num_directions
        
        # LSTM and attention layers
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
        
        # Mean network
        if self.seq2seq:
            # For seq2seq, output at each timestep
            self.mean_net = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size//2),
                nn.ReLU(),
                self.dropout2,
                nn.Linear(self.hidden_size//2, num_outputs)
            )
        else:
            # For seq2one, use global pooling + output layer
            self.global_pooling = nn.AdaptiveAvgPool1d(1)  # Pool over sequence dimension
            self.mean_net = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size//2),
                nn.ReLU(),
                self.dropout2,
                nn.Linear(self.hidden_size//2, num_outputs)
            )
        
        # Choose uncertainty network based on distribution type and conditioning
        if self.distribution_type == "evidential":
            self.uncertainty_network = EvidentialUncertaintyNetwork(
                hidden_size=self.hidden_size,
                input_size=embed_dim,
                num_outputs=num_outputs,
                dropout=dropout,
                conditioning=uncertainty_conditioning,
                seq2seq=seq2seq
            )
        elif uncertainty_conditioning == "input_aware":
            self.uncertainty_network = InputAwareUncertaintyNetwork(
                hidden_size=self.hidden_size,
                input_size=embed_dim,
                num_outputs=num_outputs,
                dropout=dropout,
                seq2seq=seq2seq
            )
        elif uncertainty_conditioning == "full":  # Full uncertainty conditioning
            self.uncertainty_network = FullUncertaintyNetwork(
                hidden_size=self.hidden_size,
                input_size=embed_dim,
                num_outputs=num_outputs,
                dropout=dropout,
                seq2seq=seq2seq
            )
        else:  # minimal (default) -- neither input nor prediction conditioning
            self.uncertainty_network = MinimalUncertaintyNetwork(
                hidden_size=self.hidden_size,
                num_outputs=num_outputs,
                dropout=dropout,
                seq2seq=seq2seq
            )
        
        # Add degrees of freedom network for Student-t distribution
        if self.distribution_type == "student_t":
            if self.seq2seq:
                self.df_net = nn.Sequential(
                    nn.Linear(self.hidden_size, self.hidden_size//2),
                    nn.ReLU(),
                    self.dropout2,
                    nn.Linear(self.hidden_size//2, num_outputs)
                )
            else:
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
        
        # Handle seq2seq vs seq2one modes
        if self.seq2seq:
            # Sequence-to-sequence: output at each timestep
            mean = self.mean_net(attended_out)
            
            # Calculate uncertainty using the selected network
            if self.distribution_type == "evidential":
                uncertainty, evidential_params = self.uncertainty_network(attended_out, x, attention_mask, mean)
                
                # Apply fixed uncertainty budget if requested
                if self.fixed_uncertainty_budget:
                    batch_size, seq_len, _ = uncertainty.shape
                    time_weights = torch.arange(1, seq_len + 1, device=uncertainty.device).float() ** 0.5
                    time_weights = time_weights.unsqueeze(0).unsqueeze(-1).expand_as(uncertainty)
                    weighted_uncertainty = uncertainty * time_weights
                    uncertainty_sum = weighted_uncertainty.sum(dim=(1, 2), keepdim=True)
                    uncertainty = weighted_uncertainty / uncertainty_sum.clamp(min=1e-8)
                
                return mean, uncertainty, evidential_params
            else:
                std = self.uncertainty_network(attended_out, x, attention_mask, mean)
                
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
        else:
            # Sequence-to-one: pool the sequence representation
            # Use attention mask to pool only over valid positions
            if attention_mask is not None:
                # Masked average pooling
                mask_expanded = attention_mask.unsqueeze(-1).expand_as(attended_out)
                masked_attended = attended_out * mask_expanded.float()
                seq_lens = attention_mask.sum(dim=1, keepdim=True).float()  # [batch_size, 1]
                pooled_out = masked_attended.sum(dim=1) / seq_lens.clamp(min=1.0)  # [batch_size, hidden_size]
            else:
                # Simple average pooling
                pooled_out = attended_out.mean(dim=1)  # [batch_size, hidden_size]
            
            # Calculate mean (single output per sequence)
            mean = self.mean_net(pooled_out)  # [batch_size, num_outputs]
            mean = mean.unsqueeze(1)  # [batch_size, 1, num_outputs] for consistency
            
            # Calculate uncertainty
            if self.distribution_type == "evidential":
                uncertainty, evidential_params = self.uncertainty_network(
                    pooled_out.unsqueeze(1), x, attention_mask, mean
                )
                return mean, uncertainty, evidential_params
            else:
                std = self.uncertainty_network(
                    pooled_out.unsqueeze(1), x, attention_mask, mean
                )
                
                if self.distribution_type == "student_t":
                    df = F.softplus(self.df_net(pooled_out.unsqueeze(1))) + 2.0
                    return mean, std, df
                else:
                    return mean, std


class InputAwareUncertaintyNetwork(nn.Module):
    """Uncertainty network that conditions on input features and hidden states."""
    
    def __init__(self, hidden_size, input_size, num_outputs, dropout, seq2seq=True):
        super().__init__()
        self.seq2seq = seq2seq
        
        self.input_projection = nn.Linear(input_size, hidden_size // 4)
        
        self.uncertainty_net = nn.Sequential(
            nn.Linear(hidden_size + hidden_size // 4, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(hidden_size // 2, num_outputs)
        )
        
    def forward(self, hidden_states, input_features, attention_mask=None, mean_predictions=None):
        if not self.seq2seq and hidden_states.shape[1] == 1:
            # Seq2one mode: use pooled input features
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).expand_as(input_features)
                masked_input = input_features * mask_expanded.float()
                seq_lens = attention_mask.sum(dim=1, keepdim=True).float()
                pooled_input = masked_input.sum(dim=1, keepdim=True) / seq_lens.clamp(min=1.0).unsqueeze(-1)
            else:
                pooled_input = input_features.mean(dim=1, keepdim=True)
            input_features = pooled_input
        
        # Project input features
        input_proj = self.input_projection(input_features)
        
        # Concatenate hidden states and input features
        combined = torch.cat([hidden_states, input_proj], dim=-1)
        
        # Predict uncertainty
        uncertainty = self.uncertainty_net(combined)
        std = F.softplus(uncertainty) + 1e-6
        
        return std


class FullUncertaintyNetwork(nn.Module):
    """Full uncertainty network that conditions on input features, hidden states, and predictions."""
    
    def __init__(self, hidden_size, input_size, num_outputs, dropout, seq2seq=True):
        super().__init__()
        self.seq2seq = seq2seq
        
        # Input feature encoder
        self.input_encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(dropout * 0.4)
        )
        
        # Temporal dynamics encoder (only for seq2seq)
        if seq2seq:
            self.temporal_encoder = nn.LSTM(
                input_size=hidden_size,
                hidden_size=hidden_size // 4,
                batch_first=True,
                bidirectional=True
            )
        
        # Prediction confidence estimator
        self.confidence_net = nn.Sequential(
            nn.Linear(num_outputs, hidden_size // 8),
            nn.ReLU(),
            nn.Linear(hidden_size // 8, hidden_size // 8)
        )
        
        # Uncertainty fusion network
        if seq2seq:
            fusion_input_size = hidden_size + hidden_size // 2 + hidden_size // 4 + hidden_size // 8
        else:
            fusion_input_size = hidden_size + hidden_size // 4 + hidden_size // 8
            
        self.uncertainty_net = nn.Sequential(
            nn.Linear(fusion_input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(hidden_size // 2, num_outputs)
        )
        
        # Temporal uncertainty dynamics (only for seq2seq)
        if seq2seq:
            self.temporal_uncertainty = nn.GRU(
                input_size=num_outputs,
                hidden_size=num_outputs,
                batch_first=True
            )
        
    def forward(self, hidden_states, input_features, attention_mask=None, mean_predictions=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        # Handle input features for seq2one mode
        if not self.seq2seq and seq_len == 1:
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).expand_as(input_features)
                masked_input = input_features * mask_expanded.float()
                seq_lens = attention_mask.sum(dim=1, keepdim=True).float()
                pooled_input = masked_input.sum(dim=1, keepdim=True) / seq_lens.clamp(min=1.0).unsqueeze(-1)
            else:
                pooled_input = input_features.mean(dim=1, keepdim=True)
            input_features = pooled_input
        
        # Encode input features
        input_encoded = self.input_encoder(input_features)
        
        # Build feature list
        feature_list = [hidden_states, input_encoded]
        
        # Encode temporal dynamics (only for seq2seq)
        if self.seq2seq:
            temporal_out, _ = self.temporal_encoder(hidden_states)
            feature_list.append(temporal_out)
        
        # Estimate prediction confidence
        if mean_predictions is not None:
            confidence = self.confidence_net(mean_predictions)
        else:
            confidence = torch.zeros(batch_size, seq_len, hidden_states.size(-1) // 8, 
                                   device=hidden_states.device)
        feature_list.append(confidence)
        
        # Fuse all features
        fused_features = torch.cat(feature_list, dim=-1)
        
        # Predict base uncertainty
        base_uncertainty = self.uncertainty_net(fused_features)
        
        # Add temporal uncertainty dynamics (only for seq2seq)
        if self.seq2seq:
            temporal_uncertainty, _ = self.temporal_uncertainty(base_uncertainty)
            final_uncertainty = base_uncertainty + 0.1 * temporal_uncertainty
        else:
            final_uncertainty = base_uncertainty
        
        # Apply softplus and add minimum value
        std = F.softplus(final_uncertainty) + 1e-6
        
        # Apply attention mask if provided
        if attention_mask is not None and self.seq2seq:
            # Set uncertainty higher for padded positions (only relevant for seq2seq)
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(std)
            std = torch.where(mask_expanded, std, std * 10.0)  # Higher uncertainty for padded
        
        return std


class MinimalUncertaintyNetwork(nn.Module):
    """Minimal uncertainty network (original implementation)."""
    
    def __init__(self, hidden_size, num_outputs, dropout, seq2seq=True):
        super().__init__()
        self.seq2seq = seq2seq
        
        self.uncertainty_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(hidden_size // 2, num_outputs)
        )
        
    def forward(self, hidden_states, input_features, attention_mask=None, mean_predictions=None):
        uncertainty = self.uncertainty_net(hidden_states)
        std = F.softplus(uncertainty) + 1e-6
        return std
    
class EvidentialUncertaintyNetwork(nn.Module):
    """Evidential uncertainty network that predicts parameters of a Normal-Inverse-Gamma distribution."""
    
    def __init__(self, hidden_size, input_size, num_outputs, dropout, conditioning="minimal", seq2seq=True):
        super().__init__()
        self.conditioning = conditioning
        self.seq2seq = seq2seq
        
        # Input feature encoder (if using input conditioning)
        if conditioning in ["input_aware", "full"]:
            self.input_projection = nn.Linear(input_size, hidden_size // 4)
        
        # Prediction confidence estimator (if using full conditioning)
        if conditioning == "full":
            self.confidence_net = nn.Sequential(
                nn.Linear(num_outputs, hidden_size // 8),
                nn.ReLU(),
                nn.Linear(hidden_size // 8, hidden_size // 8)
            )
        
        # Determine input size for evidential networks
        evidential_input_size = hidden_size
        if conditioning == "input_aware":
            evidential_input_size += hidden_size // 4
        elif conditioning == "full":
            evidential_input_size += hidden_size // 4 + hidden_size // 8
        
        # Networks for evidential parameters with better initialization
        # Gamma (precision of the mean)
        self.gamma_net = nn.Sequential(
            nn.Linear(evidential_input_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(hidden_size // 2, num_outputs)
        )
        
        # Alpha (shape parameter of Inverse-Gamma)
        self.alpha_net = nn.Sequential(
            nn.Linear(evidential_input_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(hidden_size // 2, num_outputs)
        )
        
        # Beta (rate parameter of Inverse-Gamma)
        self.beta_net = nn.Sequential(
            nn.Linear(evidential_input_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(hidden_size // 2, num_outputs)
        )
        
        # Initialize weights for stability
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights for numerical stability."""
        for net in [self.gamma_net, self.alpha_net, self.beta_net]:
            for layer in net:
                if isinstance(layer, nn.Linear):
                    # Xavier initialization with smaller scale
                    nn.init.xavier_normal_(layer.weight, gain=0.1)
                    # Initialize biases to produce reasonable initial values
                    if layer == net[-1]:  # Last layer
                        nn.init.constant_(layer.bias, -1.0)  # Will give ~0.37 after softplus
                    else:
                        nn.init.zeros_(layer.bias)
        
    def forward(self, hidden_states, input_features, attention_mask=None, mean_predictions=None):
        # Handle input features for seq2one mode
        if not self.seq2seq and hidden_states.shape[1] == 1:
            if attention_mask is not None and self.conditioning in ["input_aware", "full"]:
                mask_expanded = attention_mask.unsqueeze(-1).expand_as(input_features)
                masked_input = input_features * mask_expanded.float()
                seq_lens = attention_mask.sum(dim=1, keepdim=True).float()
                pooled_input = masked_input.sum(dim=1, keepdim=True) / seq_lens.clamp(min=1.0).unsqueeze(-1)
                input_features = pooled_input
        
        # Start with hidden states
        features = hidden_states
        
        # Add input features if conditioning is enabled
        if self.conditioning in ["input_aware", "full"]:
            input_proj = self.input_projection(input_features)
            features = torch.cat([features, input_proj], dim=-1)
        
        # Add prediction confidence if full conditioning is enabled
        if self.conditioning == "full" and mean_predictions is not None:
            confidence = self.confidence_net(mean_predictions)
            features = torch.cat([features, confidence], dim=-1)
        
        # Predict evidential parameters with better constraints
        gamma_raw = self.gamma_net(features)
        alpha_raw = self.alpha_net(features)
        beta_raw = self.beta_net(features)
        
        # Apply activation with constrained ranges
        gamma = F.softplus(gamma_raw) + 0.1  # Minimum precision
        alpha = F.softplus(alpha_raw) + 1.1  # Ensure alpha > 1, with margin
        beta = F.softplus(beta_raw) + 0.1   # Minimum rate
        
        # Clamp to reasonable ranges to prevent numerical issues
        gamma = torch.clamp(gamma, min=0.1, max=10.0)
        alpha = torch.clamp(alpha, min=1.1, max=10.0)  
        beta = torch.clamp(beta, min=0.1, max=10.0)
        
        # Calculate uncertainty with stability checks
        denominator = torch.clamp(alpha - 1.0, min=0.1)  # Ensure > 0
        uncertainty = torch.sqrt(torch.clamp(beta / denominator, min=1e-8, max=1e6))
        
        # Apply attention mask if provided (only relevant for seq2seq)
        if attention_mask is not None and self.seq2seq:
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(uncertainty)
            # Set higher uncertainty for padded positions
            uncertainty = torch.where(mask_expanded, uncertainty, uncertainty * 2.0)
        
        return uncertainty, (gamma, alpha, beta)
    
def evidential_regression_loss(y_true, gamma, alpha, beta, mu, mask=None, lambda_reg=0.01,
                             temporal_smooth_weight=0.0, diversity_weight=0.0, calibration_weight=0.0):
    """
    Evidential regression loss for Normal-Inverse-Gamma distribution.
    Fixed version that properly handles masking like other loss functions.
    """
    # Handle different input shapes and squeeze if necessary
    if len(gamma.shape) == 3 and gamma.shape[-1] == 1:
        gamma = gamma.squeeze(-1)
    if len(alpha.shape) == 3 and alpha.shape[-1] == 1:
        alpha = alpha.squeeze(-1)
    if len(beta.shape) == 3 and beta.shape[-1] == 1:
        beta = beta.squeeze(-1)
    if len(mu.shape) == 3 and mu.shape[-1] == 1:
        mu = mu.squeeze(-1)
    if len(y_true.shape) == 3 and y_true.shape[-1] == 1:
        y_true = y_true.squeeze(-1)
    
    # Create mask if not provided
    if mask is None:
        mask = (~torch.isnan(y_true)).float()
    
    # Make sure mask is float type for operations
    mask = mask.float() if isinstance(mask, torch.BoolTensor) else mask
    
    # Ensure mask has same dimensionality as other tensors
    if mask.dim() > mu.dim():
        mask = mask.squeeze(-1)  # Convert from [B,T,1] to [B,T] if necessary
    
    # Get indices of valid (real) values - this is the key fix!
    valid_indices = mask.bool().nonzero(as_tuple=True)
    
    # Only perform calculations on valid values using direct indexing
    valid_y_true = y_true[valid_indices]
    valid_mu = mu[valid_indices]
    valid_gamma = gamma[valid_indices]
    valid_alpha = alpha[valid_indices]
    valid_beta = beta[valid_indices]
    
    # Check if we have any valid values
    if len(valid_y_true) == 0:
        print("WARNING: No valid values found in evidential loss!")
        return torch.tensor(100.0, device=gamma.device, requires_grad=True)
    
    # Check for invalid values in valid inputs
    if torch.isnan(valid_y_true).any() or torch.isnan(valid_mu).any():
        print("ERROR: NaN values still present in valid values!")
        return torch.tensor(100.0, device=gamma.device, requires_grad=True)
    
    # Clamp parameters to ensure numerical stability (only on valid values)
    valid_gamma = torch.clamp(valid_gamma, min=1e-6, max=1e6)
    valid_beta = torch.clamp(valid_beta, min=1e-6, max=1e6)
    valid_alpha = torch.clamp(valid_alpha, min=1.0, max=1e6)
    
    # Add safety margin to alpha
    valid_alpha = valid_alpha + 1.0  # Now alpha >= 2.0
    
    # Error term with careful handling (only on valid values)
    error = valid_y_true - valid_mu
    
    # Clamp error to prevent extreme values
    error = torch.clamp(error, min=-1e6, max=1e6)
    error_sq = torch.clamp(error ** 2, min=1e-12, max=1e12)
    
    # Main loss components with numerical stability
    log_gamma = torch.log(valid_gamma + 1e-8)
    log_beta = torch.log(valid_beta + 1e-8)
    
    # Use torch.lgamma carefully - clamp alpha to avoid extreme values
    alpha_clamped = torch.clamp(valid_alpha, min=1.1, max=100.0)
    lgamma_alpha = torch.lgamma(alpha_clamped)
    
    # Evidence term with clamping
    evidence_term = torch.clamp(2.0 * valid_beta + valid_gamma * error_sq, min=1e-8, max=1e12)
    log_evidence = torch.log(evidence_term)
    
    # NIG loss with stability checks
    log_pi = torch.log(torch.tensor(torch.pi, device=valid_gamma.device))
    
    nig_loss = (
        0.5 * (log_pi - log_gamma) +
        alpha_clamped * log_beta -
        lgamma_alpha +
        (alpha_clamped + 0.5) * log_evidence
    )
    
    # Check for NaN/Inf in intermediate computations
    if torch.isnan(nig_loss).any() or torch.isinf(nig_loss).any():
        print("NaN/Inf detected in NIG loss computation!")
        print(f"log_gamma range: [{log_gamma.min():.6f}, {log_gamma.max():.6f}]")
        print(f"log_beta range: [{log_beta.min():.6f}, {log_beta.max():.6f}]")
        print(f"lgamma_alpha range: [{lgamma_alpha.min():.6f}, {lgamma_alpha.max():.6f}]")
        print(f"log_evidence range: [{log_evidence.min():.6f}, {log_evidence.max():.6f}]")
        
        # Replace NaN/Inf with a large but finite value
        nig_loss = torch.where(torch.isnan(nig_loss) | torch.isinf(nig_loss), 
                              torch.tensor(100.0, device=nig_loss.device), nig_loss)
    
    # Regularization term with clamping (only on valid values)
    reg_error = torch.clamp(torch.abs(error), min=1e-8, max=1e6)
    reg_term = torch.clamp(reg_error * (2.0 * valid_gamma + alpha_clamped), min=1e-8, max=1e6)
    
    # Total basic loss (average over valid values only)
    total_loss = nig_loss + lambda_reg * reg_term
    total_loss = total_loss.mean()  # Average over valid values
    
    # Add additional regularization terms if specified (use full tensors for temporal structure)
    if temporal_smooth_weight > 0:
        # Temporal smoothness: encourage smooth uncertainty over time
        # Use full tensors but apply mask appropriately
        uncertainty = torch.sqrt(torch.clamp(beta / (alpha - 1.0 + 1e-6), min=1e-8))
        if uncertainty.shape[1] > 1:  # Only if sequence length > 1
            temporal_diff = uncertainty[:, 1:] - uncertainty[:, :-1]
            # Apply mask to temporal differences
            if mask.shape[1] > 1:
                temporal_mask = mask[:, 1:] * mask[:, :-1]  # Both positions must be valid
                if temporal_mask.sum() > 0:
                    valid_temporal_diff = temporal_diff[temporal_mask.bool()]
                    temporal_loss = torch.clamp((valid_temporal_diff ** 2).mean(), min=1e-8, max=1e6)
                    total_loss = total_loss + temporal_smooth_weight * temporal_loss
    
    if diversity_weight > 0:
        # Uncertainty diversity: encourage varied uncertainty predictions
        # Use only valid uncertainty values
        valid_uncertainty = torch.sqrt(torch.clamp(valid_beta / (valid_alpha - 1.0), min=1e-8))
        if len(valid_uncertainty) > 1:
            uncertainty_var = torch.clamp(torch.var(valid_uncertainty), min=1e-8)
            diversity_loss = torch.clamp(1.0 / uncertainty_var, min=1e-8, max=1e6)
            total_loss = total_loss + diversity_weight * diversity_loss
    
    if calibration_weight > 0:
        # Calibration: uncertainty should correlate with prediction error
        # Use only valid values (already extracted above)
        valid_uncertainty = torch.sqrt(torch.clamp(valid_beta / (valid_alpha - 1.0), min=1e-8))
        valid_abs_error = torch.clamp(torch.abs(error), min=1e-8)
        
        if len(valid_uncertainty) > 1:
            try:
                correlation = torch.corrcoef(torch.stack([valid_uncertainty, valid_abs_error]))[0, 1]
                if not torch.isnan(correlation):
                    calibration_loss = torch.clamp(1.0 - correlation.abs(), min=1e-8, max=1e6)
                    total_loss = total_loss + calibration_weight * calibration_loss
            except:
                # Skip calibration if correlation computation fails
                pass
    
    # Final stability check
    if torch.isnan(total_loss) or torch.isinf(total_loss):
        print("WARNING: NaN/Inf in final loss, returning fallback value")
        total_loss = torch.tensor(10.0, device=total_loss.device, requires_grad=True)
    
    return total_loss