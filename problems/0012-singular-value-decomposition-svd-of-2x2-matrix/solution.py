import numpy as np

def svd_2x2_singular_values(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.
    
    Args:
        A: A 2x2 numpy array
    
    Returns:
        Tuple (U, S, Vt) where A ≈ U @ diag(S) @ Vt
        - U: 2x2 orthogonal matrix
        - S: length-2 array of singular values
        - Vt: 2x2 orthogonal matrix (transpose of V)
    """
    # Your code here
    B = np.matmul(A.T, A)
    
    theta_v = np.pi / 4 if B[0, 0] == B[1, 1] else 0.5 * np.arctan(2*B[0, 1] / (B[0, 0] - B[1, 1]))
    V = np.array([[np.cos(theta_v), -np.sin(theta_v)], [np.sin(theta_v), np.cos(theta_v)]])

    S = np.sqrt(np.diag(np.matmul(np.matmul(V.T, B), V)))
    sort_ind = np.argsort(S, descending=True)
    return V[:, sort_ind], S[sort_ind], V[:, sort_ind].T