def lightning_precision(precision):
    """Precision argument of pytorch_lightning.Trainer for the config value (16: mixed precision)."""
    return "16-mixed" if str(precision) == "16" else precision
