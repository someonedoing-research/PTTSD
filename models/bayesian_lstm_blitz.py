import torch
import torch.nn as nn
import torch.nn.functional as F
from blitz.modules import BayesianLSTM, BayesianLinear
from blitz.utils import variational_estimator

@variational_estimator
class BlitzBayesianLSTMSeq2One(nn.Module):
    """
    A Bayesian LSTM regressor using Blitz.
    Expects an input shape: [batch_size, seq_len, embed_dim].
    Outputs shape: [batch_size, num_outputs].
    """
    def __init__(self, embed_dim=384, hidden_dim=128, num_outputs=8, dropout=0.0):
        super().__init__()
        # A Bayesian LSTM from Blitz
        self.bayesian_lstm = BayesianLSTM(
            in_features=embed_dim, 
            out_features=hidden_dim
        )
        self.dropout = nn.Dropout(dropout)
        
        # Bayesian linear layer for final regression/classification
        self.fc = BayesianLinear(hidden_dim, num_outputs)

    def forward(self, x):
        """
        x: [batch_size, seq_len, embed_dim]
        returns: [batch_size, num_outputs]
        """
        # Pass entire sequence through the LSTM
        lstm_out, (h, c) = self.bayesian_lstm(x)
        # lstm_out: [batch_size, seq_len, hidden_dim]
        
        # Take the last time step
        last_hidden = lstm_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # Optional dropout
        dropped = self.dropout(last_hidden)
        
        # Final Bayesian linear layer
        out = self.fc(dropped)  # [batch_size, num_outputs]
        return out
    
@variational_estimator
class BlitzBayesianLSTMSeq2Seq(nn.Module):
    """
    A Bayesian LSTM regressor using Blitz.
    Expects an input shape: [batch_size, seq_len, embed_dim].
    Outputs shape: [batch_size, num_outputs].
    """
    def __init__(self, embed_dim=384, hidden_dim=128, num_outputs=8, dropout=0.0):
        super().__init__()
        # A Bayesian LSTM from Blitz
        self.bayesian_lstm = BayesianLSTM(
            in_features=embed_dim, 
            out_features=hidden_dim
        )
        self.dropout = nn.Dropout(dropout)
        
        # Bayesian linear layer for final regression/classification
        self.fc = BayesianLinear(hidden_dim, num_outputs)

    def forward(self, x):
        """
        x: [batch_size, seq_len, embed_dim]
        returns: [batch_size, num_outputs]
        """
        # Pass entire sequence through the LSTM
        lstm_out, (h, c) = self.bayesian_lstm(x) # [batch_size, seq_len, hidden_dim]
        
        # Optional dropout
        dropped = self.dropout(lstm_out) 
        
        # Final Bayesian linear layer
        out = self.fc(dropped)  # # [batch_size, seq_len, num_outputs]
        
        return out