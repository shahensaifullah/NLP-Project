import torch

SENT_DIM = 512      # sentence embedding size, same as the paper
EMBED_DIM = 128     # word embedding size (paper does not tell theirs, we keep it small)
MAX_LEN = 40        # cut off longer sentences
PAD = 0
UNK = 1


# Pick the best device available: CUDA, then Apple MPS, then plain CPU
def getDevice() -> str:
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device {device}")
    return device


# The SST files are already lowercased and PTB tokenized (see paper section 3.1),
# so splitting on whitespace is enough here
def tokenize(text: str) -> list[str]:
    return text.lower().strip().split()


def loadSst(path: str) -> list[tuple[str, int]]:
    data = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                data.append((parts[0], int(parts[1])))
            elif line.strip():
                skipped += 1   # count malformed (non-blank) lines instead of dropping silently
    if skipped:
        print(f"  warning: skipped {skipped} malformed line(s) in {path}")
    return data


# Build word vocabulary from the training data
def buildVocab(data: list[tuple[str, int]], min_freq: int = 2) -> dict[str, int]:
    counts: dict[str, int] = {}
    for text, _ in data:
        for t in tokenize(text):
            if t not in counts:
                counts[t] = 0
            counts[t] += 1

    word2idx = {"<pad>": PAD, "<unk>": UNK}
    for w in counts:
        if counts[w] >= min_freq:
            word2idx[w] = len(word2idx)
    return word2idx


# Bigram vocabulary for the DAN encoder (paper section 3.2 uses words and bi-grams)
def buildBigramVocab(data: list[tuple[str, int]], min_freq: int = 3) -> dict[str, int]:
    counts: dict[str, int] = {}
    for text, _ in data:
        toks = tokenize(text)
        for i in range(0, len(toks) - 1):
            b = toks[i] + "_" + toks[i + 1]
            if b not in counts:
                counts[b] = 0
            counts[b] += 1

    bigram2idx: dict[str, int] = {}
    for b in counts:
        if counts[b] >= min_freq:
            bigram2idx[b] = len(bigram2idx)
    return bigram2idx


# Turn one sentence into padded index tensors
def encodeSentence(text: str, word2idx: dict[str, int], bigram2idx: dict[str, int] | None = None, max_len: int = MAX_LEN):
    toks = tokenize(text)[:max_len]
    ids = [word2idx.get(t, UNK) for t in toks]
    length = len(ids)
    while len(ids) < max_len:
        ids.append(PAD)

    if bigram2idx is None:
        return ids, length

    # bigram ids, -1 means bigram not in vocabulary
    bids = []
    for i in range(0, length - 1):
        b = toks[i] + "_" + toks[i + 1]
        bids.append(bigram2idx.get(b, -1))
    while len(bids) < max_len - 1:
        bids.append(-1)
    return ids, bids, length


# Equation 1 from the paper: angular similarity
# sim(u,v) = 1 - arccos( u*v / (|u||v|) ) / pi
def angularSim(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    cos = torch.nn.functional.cosine_similarity(u, v, dim=-1)
    cos = cos.clamp(-1.0, 1.0)
    return 1.0 - torch.arccos(cos) / torch.pi
