def vocab_size(tokens, special_tokens=None):
    """Return the vocabulary size from a list of preprocessed tokens.

    Args:
        tokens: list[str] of preprocessed tokens
        special_tokens: optional list[str] of special tokens to include
    Returns:
        int: number of unique tokens in the combined vocabulary
    """
    vocab = set()
    cnt = 0
    for token in tokens:
        if token not in vocab:
            cnt += 1
            vocab.add(token)
    if special_tokens is not None:
        for token in special_tokens:
            if token not in vocab:
                vocab.add(token)
                cnt += 1
    return cnt