import torch
import torch.nn.functional as F
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> tuple[list[float], float]:
    """
    Simulates a single neuron with sigmoid activation for binary classification.
    
    Args:
        features: List of feature vectors (each a list of floats)
        labels: List of true binary labels
        weights: Neuron weights (one per feature)
        bias: Neuron bias term
    
    Returns:
        Tuple of (predicted probabilities rounded to 4 decimal places, MSE rounded to 4 decimal places)
    """
    # Your code here using PyTorch built-ins:
    # - torch.matmul() for linear combination
    # - torch.sigmoid() for activation
    # - torch.nn.functional.mse_loss() for MSE
    x = torch.tensor(features).float()
    w = torch.tensor(weights).float()
    pred = torch.sigmoid(torch.matmul(w, x.T) + bias).squeeze().numpy()
    return list(np.round(pred, decimals=4)), np.round(np.mean((pred - np.array(labels))**2), decimals=4)