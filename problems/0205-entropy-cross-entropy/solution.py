import torch

def entropy_and_cross_entropy(P: torch.Tensor, Q: torch.Tensor) -> tuple[float, float]:
    """
    Compute entropy of P and cross-entropy between P and Q.
    
    Args:
        P: True probability distribution (torch.Tensor)
        Q: Predicted probability distribution (torch.Tensor)
    
    Returns:
        Tuple of (entropy H(P), cross-entropy H(P,Q))
    """
    # Your code here
    h_p = torch.where(P > 0, -P * torch.log(P), 0.0).sum().item()
    ce = torch.where(Q > 0, -P * torch.log(Q), 0.0).sum().item()
    return h_p, ce