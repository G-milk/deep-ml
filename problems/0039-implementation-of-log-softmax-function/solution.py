import torch
from typing import List

def log_softmax(scores: List[float]) -> torch.Tensor:
    """
    Compute the log-softmax of a 1D list of scores using PyTorch.
    Args:
        scores: list of floats
    Returns:
        torch.Tensor of log-softmax values
    """
    # Your code here
    logits = torch.tensor(scores)
    logits -= logits.max()
    log_partition = torch.log(torch.exp(logits).sum())
    return logits - log_partition
