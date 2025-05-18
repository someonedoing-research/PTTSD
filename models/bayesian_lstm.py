import torch
import torch.nn as nn
from bayesian_torch.layers import LSTMReparameterization, LinearReparameterization

class BayesianTorchLSTM(nn.Module):
    """
    Simple "LSTM"-like model using the Bayesian-Torch LSTMReparameterization.
    Because LSTMReparameterization only takes (in_features, out_features, prior params),
    we treat it more like a single feed-forward gating layer across the feature dimension.
    """
    def __init__(
        self,
        in_features=384,       # e.g. embedding dimension
        out_features=128,      # "hidden dim" for the reparameterized LSTM
        num_outputs=8,         # e.g., 8 PHQ-8 items (or 1 if you want a single score)
        dropout=0.3,
        prior_mean=0.0,
        prior_variance=1.0,
        posterior_mu_init=0.0,
        posterior_rho_init=-3.0,
        bias=True
    ):
        super().__init__()

        # Reparameterized "LSTM" layer
        self.bayes_lstm = LSTMReparameterization(
            in_features=in_features,
            out_features=out_features,
            prior_mean=prior_mean,
            prior_variance=prior_variance,
            posterior_mu_init=posterior_mu_init,
            posterior_rho_init=posterior_rho_init,
            bias=bias
        )

        self.dropout = nn.Dropout(dropout)

        # Reparameterized linear layer
        self.fc = LinearReparameterization(
            in_features=out_features,
            out_features=num_outputs,
            prior_mean=prior_mean,
            prior_variance=prior_variance,
            posterior_mu_init=posterior_mu_init,
            posterior_rho_init=posterior_rho_init,
            bias=bias
        )

    def forward(self, x):
        """
        x: [batch_size, seq_len, in_features]

        Because LSTMReparameterization doesn't accept num_layers/batch_first,
        we typically flatten (batch_size * seq_len) -> feed -> unflatten -> slice last step.

        returns: [batch_size, num_outputs]
        """
        B, T, D = x.shape  # e.g., [4, 10, 384]

        # Flatten time into batch dimension
        # shape: [B*T, D]
        x_2d = x.reshape(B * T, D)

        # Pass through the reparameterized 'LSTM' weights
        # shape: [B*T, out_features]
        h_2d = self.bayes_lstm(x_2d)

        # Reshape back to [B, T, out_features]
        h_3d = h_2d.reshape(B, T, -1)

        # "Last time-step" approach
        last_hidden = h_3d[:, -1, :]  # [B, out_features]

        # Optional dropout
        dropped = self.dropout(last_hidden)

        # Final linear reparameterized output
        out = self.fc(dropped)  # [B, num_outputs]
        return out