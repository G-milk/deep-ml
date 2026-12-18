import numpy as np
def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    delta = (matrix[0][0] + matrix[1][1])**2 - 4 * (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0])
    return [(matrix[0][0] + matrix[1][1] + np.sqrt(delta)) * 0.5, (matrix[0][0] + matrix[1][1] - np.sqrt(delta)) * 0.5]