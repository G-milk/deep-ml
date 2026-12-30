def lora_param_count(num_layers: int, d_model: int, num_target_matrices: int, rank: int) -> dict:
    """Compute LoRA vs full fine-tuning parameter counts."""
    lora_params = d_model * rank * 2 * num_layers * num_target_matrices
    full_params = d_model * d_model * num_layers * num_target_matrices
    return dict(lora_params=lora_params, full_params=full_params, compression_ratio=d_model/(2*rank))