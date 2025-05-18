from models.transformer_model import ViTModel
# import resnet34   # Your existing ResNet34 model class


def get_model(model_name, **kwargs):
    """
    Factory method to return the desired model class.
    """
    if model_name == "transformer_model":
        print("[Info] Transformer Model")
        return ViTModel(**kwargs)
    else:
        raise ValueError(f"Unknown model name: {model_name}")