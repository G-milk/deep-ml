import torch

def calculate_covariance_matrix(vectors) -> torch.Tensor:
    """
    Calculate the covariance matrix for given feature vectors using PyTorch.
    Input: 2D array-like of shape (n_features, n_observations).
    Returns a tensor of shape (n_features, n_features).
    """
    v_t = torch.as_tensor(vectors, dtype=torch.float)
    # Your implementation here
    mu = v_t.mean(1, keepdim=True)
    return (1 / (torch.tensor(v_t.shape[1]) - 1)) * torch.matmul((v_t-mu), (v_t-mu).T)
