# IAM-OnDB character vocabulary
IAM_CHARS = [' ', '!', '"', '#', "'", '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', ']', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
CHAR_TO_IDX = {c: i for i, c in enumerate(IAM_CHARS)}
PAD_IDX = 80
UNCOND_IDX = 81
VOCAB_SIZE = 82
MAX_TEXT_LEN = 64

def text_to_indices(text, max_len=MAX_TEXT_LEN):
    indices = [CHAR_TO_IDX.get(c, PAD_IDX) for c in text[:max_len]]
    while len(indices) < max_len:
        indices.append(PAD_IDX)
    return indices
