import re

def encode(vocab, text):
    tokens = re.split(r"([\,\.\:\;\?\_\!\"\(\)\']|--|\s)", text)
    ids = []
    idx = 0
    for token in tokens:
        token = token.strip()
        if token != '':
            if token in vocab:
                ids.append(vocab[token])
            else:
                ids.append(vocab['<|unk|>'])
    return ids

def decode(vocab, ids):
    vocab_inv = {_id: k for k, _id in vocab.items()}
    text = ' '.join([vocab_inv[k] for k in ids])
    return re.sub(r"\s+([\,\.\:\;\?\_\!\"\(\)\']|--)", r"\1", text)

def tokenize(vocab, text, mode):
    """
    vocab: dict[str, int] containing '<|unk|>' and '<|endoftext|>'
    text: str (if mode='encode') or list[int] (if mode='decode')
    mode: 'encode' or 'decode'
    """
    if mode == 'encode':
        return encode(vocab, text)
    elif mode == 'decode':
        return decode(vocab, text)