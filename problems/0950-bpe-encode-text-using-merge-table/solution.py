def bpe_encode(text, token_to_id, merges):
    # Your code here
    raw_ids = [token_to_id[c] for c in text]
    
    while True:
        merged_ids = []
        flag = False
        i = 0
        while i < len(raw_ids) - 1:
            if (raw_ids[i], raw_ids[i+1]) in merges:
                merged_ids.append(merges[(raw_ids[i], raw_ids[i+1])])
                i += 2
                flag = True
            else:
                merged_ids.append(raw_ids[i])
                i += 1
        if i == len(raw_ids) - 1:
            merged_ids.append(raw_ids[-1])
        
        raw_ids = merged_ids
        
        if not flag:
            break
    return merged_ids
        