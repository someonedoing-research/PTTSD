import copy


class EarlyStopping:
    """
    Early stopping utility to stop training when validation metric doesn't improve.
    Also tracks and stores best metrics achieved during training.
    """
    def __init__(self, patience=5, verbose=True):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.best_state_dict = None
        self.best_metrics = {}  # Store all best metrics
        self.early_stop = False
        self.epoch = 0

    def step(self, val_loss, model, metrics=None):
        """
        Update early stopping state based on validation loss.
        
        Args:
            val_loss: Validation loss to monitor for early stopping
            model: Model to save state of
            metrics: Dictionary of additional metrics to track
        """
        if self.best_loss is None or val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_state_dict = copy.deepcopy(model.state_dict())
            self.counter = 0
            # Save best metrics
            if metrics:
                self.best_metrics = copy.deepcopy(metrics)
            
            if self.verbose:
                print(f"EarlyStopping: New best val_loss {val_loss:.4f} at epoch {self.epoch+1}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping: No improvement for {self.counter} epochs (best {self.best_loss:.4f})")
            if self.counter >= self.patience:
                self.early_stop = True
        self.epoch += 1

    def restore_best_weights(self, model):
        """Restore model to best weights."""
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            
    def get_best_metrics(self):
        """Return the best metrics achieved."""
        return self.best_metrics