import torch
import torch.nn as nn
import torch.nn.functional as F

class AblationLSTMSeq2Seq(nn.Module):
    """
    Probabilistic LSTM with options to ablate different components for study.
    """
    def __init__(self, embed_dim=384, hidden_dim=50, num_layers=2, bidirectional=True, 
                 num_outputs=1, dropout=0.3, fixed_uncertainty_budget=False,
                 distribution_type="gaussian", use_attention=True, use_residual=True, 
                 use_variance=True):
        super().__init__()
        self.fixed_uncertainty_budget = fixed_uncertainty_budget
        self.bidirectional = bidirectional
        self.distribution_type = distribution_type.lower()
        self.use_attention = use_attention
        self.use_residual = use_residual
        self.use_variance = use_variance
        
        num_directions = 2 if bidirectional else 1
        self.hidden_size = hidden_dim * num_directions
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Optional attention mechanism
        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=self.hidden_size, 
                num_heads=4,
                batch_first=True,
                dropout=dropout
            )
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout * 0.4)
        
        # Mean network
        self.mean_net = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size//2),
            nn.ReLU(),
            self.dropout2,
            nn.Linear(self.hidden_size//2, num_outputs)
        )
        
        # Optional std network for probabilistic output
        if use_variance:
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
        # Pass sequence through LSTM
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout1(lstm_out)
        
        # Apply attention if enabled
        if self.use_attention:
            # Generate padding mask from input if not provided
            key_padding_mask = None
            if attention_mask is not None:
                key_padding_mask = ~attention_mask  # Invert for MultiheadAttention
                
            attended_out, _ = self.attention(
                query=lstm_out,
                key=lstm_out,
                value=lstm_out,
                key_padding_mask=key_padding_mask
            )
            
            # Apply residual connection if enabled
            if self.use_residual:
                encoded = lstm_out + attended_out
            else:
                encoded = attended_out
        else:
            # No attention, just use LSTM output
            encoded = lstm_out
        
        # Calculate mean
        mean = self.mean_net(encoded)
        
        # If not using variance, return only mean
        if not self.use_variance:
            return mean, None
            
        # Calculate std
        std = F.softplus(self.std_net(encoded)) + 1e-6
        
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
            df = F.softplus(self.df_net(encoded)) + 2.0  # df > 2 for finite variance
            return mean, std, df
        else:
            return mean, std