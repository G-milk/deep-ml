import re

def bpe_decode(ids, vocab):
    """
    Args:
        ids: list[int] - token IDs to decode
        vocab: dict[int, str] - mapping from token ID to token string
    Returns:
        str - the decoded text
    """
    out = ''
    for _id in ids:
        word = vocab[_id]
        if word[0] == 'G':
            out += ' '+word[1:]
        else:
            out += word
    return out