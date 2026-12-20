import torch
import torch.nn.functional as F

def softmax(scores: list[float]) -> list[float]:
    """
    Compute the softmax activation function using PyTorch's built-in API.
    Input:
      - scores: list of floats (logits)
    Returns:
      - list of floats representing the softmax probabilities.
    """
    # Your implementation here
    scores_t = torch.tensor(scores)
    scores_t -= scores_t.max()
    scores_exp = torch.exp(scores_t)
    return list((scores_exp / scores_exp.sum()).numpy())
