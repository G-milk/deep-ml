import numpy as np

def masked_avg_logprob(logits, labels, selection_mask):
    # Your code here
    logits = np.array(logits, dtype=float)
    labels = np.array(labels, dtype=int)
    selection_mask = np.array(selection_mask, dtype=float)
    logits = logits - np.max(logits, 2, keepdims=True)
    labels_one_hot = np.eye(logits.shape[2])[labels]
    log_prob = logits - np.log(np.sum(np.exp(logits), 2, keepdims=True))
    selected = selection_mask.sum()
    if selected == 0:
        return 0.0
    return ((labels_one_hot * log_prob).sum(2) * selection_mask).sum() / selected
