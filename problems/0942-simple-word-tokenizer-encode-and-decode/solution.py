import re

def encode(text, vocab):
    tokens = re.split(r"([\,\.\:\;\?\_\!\"\(\)\']|--|\s)", text)
    return [vocab[token] for token in tokens if token.strip() != '']

def decode(ids, vocab):
    vocab_rev = {id: token for token, id in vocab.items()}
    text = ' '.join([vocab_rev[idx] for idx in ids])
    return re.sub(r"\s+([\,\.\:\;\?\_\!\"\(\)\']|--)", r"\1", text)
