import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineLSTM(nn.Module):
    """
    A simple LSTM regressor without uncertainty estimation.
    Expects input shape: [batch_size, seq_len, embed_dim].
    Outputs shape: [batch_size, num_outputs].
    """
    def __init__(self, embed_dim=384, hidden_dim=128, lstm_num_layers=3, lstm_bidirectional=False, num_outputs=1, dropout=0.3):
        super().__init__()
        # A standard LSTM from PyTorch
        self.lstm_bidirectional = lstm_bidirectional
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_num_layers,
            bidirectional=lstm_bidirectional,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

        # Adjust the input size of the fully connected layer for bidirectionality
        fc_input_dim = hidden_dim * 2 if lstm_bidirectional else hidden_dim
        self.fc = nn.Linear(fc_input_dim, num_outputs)

    def forward(self, x):
        """
        x: [batch_size, seq_len, embed_dim]
        returns: [batch_size, num_outputs]
        """
        lstm_out, (h, c) = self.lstm(x)  # lstm_out: [batch_size, seq_len, hidden_dim]
        last_hidden = lstm_out[:, -1, :] # take the last time step -> [batch_size, hidden_dim]
        dropped = self.dropout(last_hidden)
        out = self.fc(dropped)          # [batch_size, num_outputs] TODO: [batch_size, seq_len, num_outputs]
        return out

class PaperBLSTMRegressor(nn.Module):
    """
    A bidirectional LSTM regressor based on the paper description:
    - 2 layers of stacked Bidirectional LSTM with 200 hidden units each
    - Feedforward layers with sizes (500, 100, 60, 1)
    - ReLU activations
    
    Expects input shape: [batch_size, seq_len, embed_dim].
    Outputs shape: [batch_size, 1] (PHQ score).
    """
    def __init__(self, embed_dim=512, hidden_dim=200, lstm_num_layers=2, lstm_bidirectional=True, dropout=0.3, num_outputs=1):
        super().__init__()
        
        # 2 layers of stacked Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_num_layers,
            bidirectional=lstm_bidirectional,
            batch_first=True,
            dropout=dropout
        )
        
        # Feedforward layers with ReLU activations (500, 100, 60, 1)
        self.fc1 = nn.Linear(hidden_dim * 2, 500)  # *2 because bidirectional
        self.fc2 = nn.Linear(500, 100)
        self.fc3 = nn.Linear(100, 60)
        self.fc4 = nn.Linear(60, num_outputs)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch_size, seq_len, embed_dim]
        
        Returns:
            Tensor of shape [batch_size, 1] containing the predicted PHQ score
        """
        # Pass through LSTM layers
        lstm_out, _ = self.lstm(x)  # lstm_out: [batch_size, seq_len, hidden_dim*2]
        
        # Use the last time step's hidden state
        last_hidden = lstm_out[:, -1, :]  # [batch_size, hidden_dim*2]
        
        # Pass through feedforward layers with ReLU activations
        x = F.relu(self.fc1(last_hidden))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc4(x)
        
        return x
    
class PaperBLSTMRegressorSeq2Seq(nn.Module):
    """
    A sequence-to-sequence version of the PaperBLSTMRegressor.
    This model outputs predictions for each time step in the sequence.
    
    Architecture:
    - 2 layers of stacked Bidirectional LSTM with 200 hidden units each
    - Feedforward layers with sizes (500, 100, 60, num_outputs) at each time step
    - ReLU activations
    
    Expects input shape: [batch_size, seq_len, embed_dim]
    Outputs shape: [batch_size, seq_len, num_outputs]
    """
    def __init__(self, embed_dim=512, hidden_dim=200, lstm_num_layers=2, 
                lstm_bidirectional=True, dropout=0.3, num_outputs=1):
        super().__init__()
        
        # 2 layers of stacked Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_num_layers,
            bidirectional=lstm_bidirectional,
            batch_first=True,
            dropout=dropout
        )
        
        # Feedforward layers with ReLU activations
        lstm_output_dim = hidden_dim * 2 if lstm_bidirectional else hidden_dim
        self.fc1 = nn.Linear(lstm_output_dim, 500)
        self.fc2 = nn.Linear(500, 100)
        self.fc3 = nn.Linear(100, 60)
        self.fc4 = nn.Linear(60, num_outputs)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, attention_mask=None):
        """
        Args:
            x: Input tensor of shape [batch_size, seq_len, embed_dim]
            attention_mask: Optional binary mask of shape [batch_size, seq_len]
                           where 1 indicates valid positions and 0 indicates padding
        
        Returns:
            Tensor of shape [batch_size, seq_len, num_outputs]
        """
        # Pass through LSTM layers
        lstm_out, _ = self.lstm(x)  # lstm_out: [batch_size, seq_len, hidden_dim*2]
        
        # Apply feedforward network to each timestep
        batch_size, seq_len, _ = lstm_out.shape
        
        # Reshape to process all timesteps at once
        reshaped = lstm_out.reshape(batch_size * seq_len, -1)
        
        # Pass through feedforward layers with ReLU activations
        x = F.relu(self.fc1(reshaped))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc4(x)
        
        # Reshape back to [batch_size, seq_len, num_outputs]
        outputs = x.reshape(batch_size, seq_len, -1)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            # Expand mask to match output dimensions
            mask = attention_mask.unsqueeze(-1).expand_as(outputs)
            outputs = outputs * mask
            
        return outputs

class BaseLineLSTMSeq2Seq(nn.Module):
    def __init__(self, input_size, hidden_dim, num_layers, num_outputs, dropout=0.0):
        """
        Args:
            input_size (int): Number of input features per time step.
            hidden_dim (int): Number of features in the hidden state of the LSTM.
            num_layers (int): Number of stacked LSTM layers.
            num_outputs (int): Number of output features per time step.
            dropout (float): Dropout probability for the LSTM layers.
        """
        super(BaseLineLSTMSeq2Seq, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, num_outputs)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, seq_len, input_size].

        Returns:
            torch.Tensor: Output tensor of shape [batch_size, seq_len, num_outputs].
        """
        # Pass input through LSTM
        lstm_out, _ = self.lstm(x)  # lstm_out: [batch_size, seq_len, hidden_dim]

        # Apply the fully connected layer to each time step
        output = self.fc(lstm_out)  # output: [batch_size, seq_len, num_outputs]

        return output