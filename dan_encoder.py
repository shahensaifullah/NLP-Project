# DAN encoder from paper section 3.2:
# word and bigram embeddings are averaged together and then passed
# through a feedforward deep neural network -> 512 dim sentence embedding.
# Compute time is linear O(n) in the sentence length.

import torch
from torch import nn

from common import SENT_DIM, EMBED_DIM, PAD, getDevice, loadSst, buildVocab, buildBigramVocab, encodeSentence


class DanEncoder(nn.Module):
    def __init__(self, voc_size: int, bigram_voc_size: int):
        super().__init__()
        self.word_emb = nn.Embedding(voc_size, EMBED_DIM, padding_idx=PAD)
        self.bigram_emb = nn.Embedding(bigram_voc_size + 1, EMBED_DIM, padding_idx=bigram_voc_size)
        self.no_bigram = bigram_voc_size  # index used for "bigram not in vocab"

        # the feedforward DNN
        self.dnn = nn.Sequential(
            nn.Linear(EMBED_DIM, SENT_DIM),
            nn.ReLU(),
            nn.Linear(SENT_DIM, SENT_DIM),
            nn.ReLU(),
            nn.Linear(SENT_DIM, SENT_DIM)
        )

    def forward(self, word_ids: torch.Tensor, bigram_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # replace -1 (unknown bigram) by the padding index
        bigram_ids = torch.where(bigram_ids < 0, self.no_bigram, bigram_ids)

        we = self.word_emb(word_ids)        # (batch, max_len, emb)
        be = self.bigram_emb(bigram_ids)    # (batch, max_len-1, emb)

        # average words and bigrams together, padding embeds to zero
        s = we.sum(dim=1) + be.sum(dim=1)
        n = (2 * lengths - 1).clamp(min=1).unsqueeze(1)  # words + bigrams per sentence
        avg = s / n

        return self.dnn(avg)


# Small demo when the file is run directly
if __name__ == "__main__":
    device = getDevice()

    train = loadSst("data/sst2/train.tsv")
    word2idx = buildVocab(train)
    bigram2idx = buildBigramVocab(train)
    print(f"Vocabulary size: {len(word2idx)}, bigrams: {len(bigram2idx)}")

    enc = DanEncoder(len(word2idx), len(bigram2idx)).to(device)
    print(f"DAN encoder parameters: {sum(p.numel() for p in enc.parameters())}")

    ids, bids, length = encodeSentence(train[0][0], word2idx, bigram2idx)
    w = torch.tensor([ids]).to(device)
    b = torch.tensor([bids]).to(device)
    length_t = torch.tensor([length]).to(device)

    emb = enc(w, b, length_t)
    print(f"Input sentence: {train[0][0]}")
    print(f"Sentence embedding shape: {emb.shape}")
