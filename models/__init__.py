from .simple_cnn import SimpleCNN
from .improved_cnn import ImprovedCNN


def build_model(config):
    if config.model_name == "simple":
        return SimpleCNN(config.num_classes, bool(config.use_batchnorm), config.dropout or 0.0)
    if config.model_name == "improved":
        return ImprovedCNN(config.num_classes)
    if config.model_name == "optimized":
        from .optimized_cnn import OptimizedCNN
        return OptimizedCNN(config.num_classes, config.local_share)
    raise ValueError(config.model_name)
