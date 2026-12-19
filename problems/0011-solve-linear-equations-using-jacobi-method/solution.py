import torch


def solve_jacobi(A, b, n) -> torch.Tensor:
    """
    Solve Ax = b using the Jacobi iterative method for n iterations.
    A: (m,m) tensor; b: (m,) tensor; n: number of iterations.
    Returns a 1-D tensor of length m, rounded to 4 decimals.
    """
    A_t = torch.as_tensor(A, dtype=torch.float)
    b_t = torch.as_tensor(b, dtype=torch.float)
    # Your implementation here
    n_var = b_t.shape[0]
    mask = 1 - torch.eye(n_var)
    x = torch.zeros_like(b_t)
    
    for i in range(n):
        x = (b_t - torch.matmul(mask * A_t, x)) / A_t.diag()
    return x
