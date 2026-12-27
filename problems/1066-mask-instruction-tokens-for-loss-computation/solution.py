def mask_instruction_loss(batch, pad_token_id, ignore_index=-100):
    # Your code here
    max_seq_len = max(list(map(lambda x: len(x['tokens']), batch)))
    output = {}
    output['inputs'] = list(map(lambda x: x['tokens'][:min(len(x['tokens']), max_seq_len - 1)] + [pad_token_id] * (max_seq_len - 1 - len(x['tokens'])), batch))
    output['targets'] = list(map(lambda x: [ignore_index] * (x['instruction_length']-1) + x['tokens'][x['instruction_length']:min(len(x['tokens']), max_seq_len)] + [pad_token_id] * int(len(x['tokens']) < max_seq_len) + [ignore_index] * max(0, max_seq_len - 1 - len(x['tokens'])), batch))
    return output