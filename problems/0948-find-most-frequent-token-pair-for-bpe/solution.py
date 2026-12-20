def most_frequent_pair(sequences):
    """
    Args:
        sequences: list[list[int]] - list of token ID sequences
    Returns:
        tuple(int, int) or None - the most frequent adjacent pair, with ties
        broken by first appearance. Returns None if no pair exists.
    """
    pair_cnt_map = {}
    for seq in sequences:
        for i in range(len(seq)-1):
            if (seq[i], seq[i+1]) not in pair_cnt_map:
                pair_cnt_map[(seq[i], seq[i+1])] = 1
            else:
                pair_cnt_map[(seq[i], seq[i+1])] += 1
    max_cnt = 0
    most_freq_pair = None
    for pair, cnt in pair_cnt_map.items():
        if cnt > max_cnt:
            most_freq_pair = pair
            max_cnt = cnt
    return most_freq_pair

            