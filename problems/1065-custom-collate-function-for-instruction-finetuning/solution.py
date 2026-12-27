def custom_collate(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None):
    # Your code here
    out = {}
    if allowed_max_length is None:
        allowed_max_length = max(list(map(lambda x: len(x), batch)))
    out['inputs'] = list(map(lambda seq: [_id for _id in seq[:min(allowed_max_length, len(seq))]] + [pad_token_id] * max(0, allowed_max_length - len(seq)), batch))
    out['targets'] = list(map(lambda seq: [_id for _id in seq[1:min(allowed_max_length+1, len(seq))]] + [pad_token_id] * int(len(seq) - 1 < allowed_max_length) + [ignore_index] * max(0, allowed_max_length - len(seq)), batch))
    return out