# Replicates Figure 1 of the paper: pairwise sentence similarity scores
# computed directly from the sentence embeddings with Eq. 1 (angular
# similarity). Our encoders are trained on movie review text only, so the
# demo sentences stay in that domain (Google trained on the whole web).
#
# Run train_transfer.py first, it saves the pre-trained encoder weights.

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import getDevice, loadSst, buildVocab, buildBigramVocab, encodeSentence, angularSim
from dan_encoder import DanEncoder
from transformer_encoder import TransformerEncoder

# three pairs: two positive, two negative, two about the story
SENTENCES = [
    "this film is really wonderful",
    "i truly loved this great movie",
    "a boring and terrible picture",
    "the worst movie i have ever seen",
    "the story is about a young boy",
    "the plot follows a little kid",
]

device = getDevice()

train = loadSst("data/sst2/train.tsv")
word2idx = buildVocab(train)
bigram2idx = buildBigramVocab(train)


def getEmbedding(enc, kind: str, text: str) -> torch.Tensor:
    ids, bids, length = encodeSentence(text, word2idx, bigram2idx)
    w = torch.tensor([ids]).to(device)
    b = torch.tensor([bids]).to(device)
    length_t = torch.tensor([length]).to(device)
    with torch.no_grad():
        if kind == "dan":
            return enc(w, b, length_t)
        return enc(w, length_t)


fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for plot_i, (kind, name) in enumerate([("dan", "USE_D (DAN)"), ("transformer", "USE_T (Transformer)")]):
    if kind == "dan":
        enc = DanEncoder(len(word2idx), len(bigram2idx)).to(device)
    else:
        enc = TransformerEncoder(len(word2idx)).to(device)
    enc.load_state_dict(torch.load(f"{kind}_encoder.pt", map_location=device))
    enc.eval()

    print(f"\n=== {name} - angular similarity (Eq. 1) ===")
    n = len(SENTENCES)
    sim = torch.zeros(n, n)
    embs = [getEmbedding(enc, kind, s) for s in SENTENCES]
    for i in range(0, n):
        for j in range(0, n):
            sim[i, j] = angularSim(embs[i], embs[j])

    for i in range(0, n):
        row = " ".join([f"{sim[i, j]:.2f}" for j in range(0, n)])
        print(f"  {row}   {SENTENCES[i]}")

    ax = axes[plot_i]
    ax.imshow(sim.numpy(), cmap="YlOrRd", vmin=sim.min().item(), vmax=1.0)
    ax.set_title(f"{name}")
    labels = [s[:28] for s in SENTENCES]
    ax.set_xticks(range(0, n))
    ax.set_yticks(range(0, n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)

plt.suptitle("Sentence similarity with Eq. 1, like Figure 1 in the paper")
plt.tight_layout()
plt.savefig("heatmap.png", dpi=120, bbox_inches="tight")
print("\nSaved heatmap.png")
