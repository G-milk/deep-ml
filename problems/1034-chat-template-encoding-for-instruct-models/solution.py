def _encode_text(header: str, text: str = None):
    if text is None:
        return [2] + [ord(c) for c in header] + [3] + [ord('\n'), ord('\n')]
    return [2] + [ord(c) for c in header] + [3] + [ord('\n'), ord('\n')] + [ord(c) for c in text] + [4]

def encode_chat(user_message: str, system_message: str = None) -> list:
    """
    Build a Llama-3-style chat template token sequence.

    Args:
        user_message: the user's message (string)
        system_message: optional system message (string). If None, use
            "You are a helpful assistant.".

    Returns:
        A list of integer token IDs.
    """
    token_seq = [1]
    
    # System Header & Message
    if system_message is None:
        system_message = 'You are a helpful assistant.'
    token_seq += _encode_text('system', system_message)

    # User Header + Message
    token_seq += _encode_text('user', user_message)

    # Assistant
    token_seq += _encode_text('assistant')

    return token_seq