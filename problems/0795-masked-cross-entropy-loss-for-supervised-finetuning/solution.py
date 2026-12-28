import numpy as np

def masked_ce_loss(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
    """
    Compute mean cross-entropy loss over masked (response) positions only.

    Args:
        logits: (seq_len, vocab_size) array of unnormalized scores.
        targets: (seq_len,) array of integer target token ids.
        mask: (seq_len,) boolean array; True = include in loss.

    Returns:
        Mean cross-entropy over positions where mask is True (float).
    """
    logits = logits - np.max(logits, axis=1, keepdims=True)
    prob = np.exp(logits)
    prob = prob / np.sum(prob, axis=1, keepdims=True)
    target_ind = np.eye(logits.shape[1], dtype=float)[targets]
    log_softmax = -(target_ind * np.log(prob)).sum(1)
    if not np.any(mask):
        return 0.0
    return log_softmax[mask].mean()