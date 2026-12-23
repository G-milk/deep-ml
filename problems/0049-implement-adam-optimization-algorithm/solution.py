import torch

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10) -> torch.Tensor:
    """
    Implements Adam optimization algorithm using PyTorch's built-in optimizer.

    Args:
        f: The objective function to be optimized
        grad: A function that computes the gradient (unused; autograd is used instead)
        x0: Initial parameter values (torch.Tensor)
        learning_rate: The step size (default: 0.001)
        beta1: Exponential decay rate for the first moment estimates (default: 0.9)
        beta2: Exponential decay rate for the second moment estimates (default: 0.999)
        epsilon: A small constant for numerical stability (default: 1e-8)
        num_iterations: Number of iterations to run the optimizer (default: 10)

    Returns:
        torch.Tensor: Optimized parameters
    """
    # Your code here
    param = x0
    param.requires_grad = True
    moment_1 = torch.zeros_like(param, dtype=param.dtype)
    moment_2 = torch.zeros_like(param, dtype=param.dtype)
    beta_1_t = beta1
    beta_2_t = beta2
    for i in range(num_iterations):
        y = f(param)
        (gradient,) = torch.autograd.grad(outputs=y, inputs=param)
        print(f"Iteration {i}: Gradient: {gradient}")  # Debugging line
        moment_1 = moment_1 * beta1 + gradient * (1 - beta1)
        moment_2 = moment_2 * beta2 + torch.pow(gradient, 2) * (1 - beta2)
        # bias-corrected moment estimate
        moment_1_corrected = moment_1 / (1 - beta_1_t)
        moment_2_corrected = moment_2 / (1 - beta_2_t)
        beta_1_t *= beta1
        beta_2_t *= beta2
        param = param - learning_rate * moment_1_corrected / (torch.sqrt(moment_2_corrected) + epsilon)
    return param.detach()
