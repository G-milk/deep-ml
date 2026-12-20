def build_vocab(tokens):
    """
    Build a vocabulary dictionary from a list of tokens.

    Args:
        tokens: list of string tokens

    Returns:
        Dict mapping each unique token (sorted) to a unique integer ID starting from 0.
    """
    tokens = sorted(tokens)
    vocab = {}
    idx = 0
    for token in tokens:
        if token not in vocab:
            vocab[token] = idx
            idx += 1
    return vocab
