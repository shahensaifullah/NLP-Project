# Transformer encoder from paper section 3.1:
# self attention computes context aware word representations, these are
# summed element-wise and divided by sqrt(sentence length) (footnote 3)
# -> 512 dim sentence embedding. Attention is built by hand like in the
# lecture we did it(w_q, w_k, w_v), not with nn.MultiheadAttention.

import math
import torch
from torch import nn

from common import SENT_DIM, EMBED_DIM, MAX_LEN, PAD, getDevice, loadSst, buildVocab, encodeSentence

HEADS = 4
ATTN_SIZE = 32   # size of one attention head
LAYERS = 2


class SingleHeadAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w_q = nn.Linear(dim, ATTN_SIZE, bias=False)
        self.w_k = nn.Linear(dim, ATTN_SIZE, bias=False)
        self.w_v = nn.Linear(dim, ATTN_SIZE, bias=False)
        self.sm = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q = self.w_q(x)                       # (batch, len, attn)
        k = self.w_k(x)
        v = self.w_v(x)
        d = math.sqrt(ATTN_SIZE)

        scores = torch.matmul(q, k.transpose(1, 2)) / d   # (batch, len, len)
        # padding positions get a very small score so softmax ignores them
        scores = scores.masked_fill(mask.unsqueeze(1) == 0, -1e9)
        return torch.matmul(self.sm(scores), v)


class SelfAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.singleheads = nn.ModuleList([SingleHeadAttention(dim) for i in range(0, HEADS)])
        self.w_o = nn.Linear(HEADS * ATTN_SIZE, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = []
        for a in self.singleheads:
            z.append(a(x, mask))
        zr = torch.cat(z, dim=-1)
        return self.w_o(zr)


class FeedForward(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.ReLU(),
            nn.Linear(2 * dim, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class EncoderBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = SelfAttention(dim)
        self.feedfwd = FeedForward(dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x + self.attn(x, mask))     # add and normalize
        y = self.norm2(z + self.feedfwd(z))
        return y


# Fixed sinusus positional encoding (Vaswani et al. 2017), so the attention
# can take the ordering of the words into account
def positionalEncoding(max_len: int, dim: int) -> torch.Tensor:
    pe = torch.zeros(max_len, dim)
    pos = torch.arange(0, max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TransformerEncoder(nn.Module):
    def __init__(self, voc_size: int):
        super().__init__()
        self.word_emb = nn.Embedding(voc_size, EMBED_DIM, padding_idx=PAD)
        self.register_buffer("pe", positionalEncoding(MAX_LEN, EMBED_DIM))
        self.blocks = nn.ModuleList([EncoderBlock(EMBED_DIM) for i in range(0, LAYERS)])
        self.out = nn.Linear(EMBED_DIM, SENT_DIM)

    def forward(self, word_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = (word_ids != PAD).int()          # (batch, len)

        h = self.word_emb(word_ids) + self.pe[:word_ids.shape[1]]
        for b in self.blocks:
            h = b(h, mask)

        # element-wise sum of all word positions, padding zeroed out,
        # then divide by sqrt(length) like in footnote 3 of the paper
        h = h * mask.unsqueeze(2)
        s = h.sum(dim=1)
        s = s / torch.sqrt(lengths.clamp(min=1).float()).unsqueeze(1)

        return self.out(s)


# Small demo when the file is run directly
if __name__ == "__main__":
    device = getDevice()

    train = loadSst("data/sst2/train.tsv")
    word2idx = buildVocab(train)
    print(f"Vocabulary size: {len(word2idx)}")

    enc = TransformerEncoder(len(word2idx)).to(device)
    print(f"Transformer encoder parameters: {sum(p.numel() for p in enc.parameters())}")

    ids, length = encodeSentence(train[0][0], word2idx)
    w = torch.tensor([ids]).to(device)
    length_t = torch.tensor([length]).to(device)

    emb = enc(w, length_t)
    print(f"Input sentence: {train[0][0]}")
    print(f"Sentence embedding shape: {emb.shape}")
