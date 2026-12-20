import re

def tokenize_text(text: str) -> list:
    """
    Split raw text into tokens using regex-based splitting on whitespace
    and punctuation. Returns a list of non-empty stripped tokens.
    """
    tokens = re.split( r"([\,\.\:\;\?\_\!\"\(\)\']|--|[\s]+)", text.strip())
    return  [token for token in tokens if token.strip() != '']