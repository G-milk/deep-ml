def replace_pair(sequences, pair, new_id):
    # Your code here
    for j, seq in enumerate(sequences):
        new_seq = []
        i = 0
        while(i < len(seq) - 1):
            if (seq[i], seq[i+1]) == pair:
                new_seq.append(new_id)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        if i == len(seq) - 1:
            new_seq.append(seq[-1])
        sequences[j] = new_seq
    return sequences

