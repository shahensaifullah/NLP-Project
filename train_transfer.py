# Usage: python3 train_transfer.py            runs everything
#        python3 train_transfer.py <stage>    runs one stage (dan_pre, dan_exp,
#                                             tr_pre, tr_exp, table), progress
#                                             is saved so stages can be resumed

import sys
import json
import os
import torch
from torch import nn
from torch import optim

from common import SENT_DIM, getDevice, loadSst, buildVocab, buildBigramVocab, encodeSentence
from dan_encoder import DanEncoder
from transformer_encoder import TransformerEncoder

SEED = 42
DAN_PRETRAIN_EPOCHS = 30
TR_PRETRAIN_EPOCHS = 4       # per call of the tr_pre stage (resumable)
PRETRAIN_LR = 1e-3
HEAD_EPOCHS = 60
SCRATCH_EPOCHS = 8
BATCH_SIZE = 64
SIZES = [100, 250, 500, 1000, 2000, 4000, 6919]   # 6919 = full training set

torch.manual_seed(SEED)
device = getDevice()


# ---- data preparation ----

train = loadSst("data/sst2/train.tsv")
dev = loadSst("data/sst2/dev.tsv")
word2idx = buildVocab(train)
bigram2idx = buildBigramVocab(train)
voc_size = len(word2idx)
print(f"Train: {len(train)}, Dev: {len(dev)}, Vocabulary: {voc_size}, Bigrams: {len(bigram2idx)}")


def encodeAll(data: list[tuple[str, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    W, B, L, Y = [], [], [], []
    for text, label in data:
        ids, bids, length = encodeSentence(text, word2idx, bigram2idx)
        W.append(ids)
        B.append(bids)
        L.append(length)
        Y.append(label)
    return (torch.tensor(W).to(device), torch.tensor(B).to(device),
            torch.tensor(L).to(device), torch.tensor(Y).to(device))


train_W, train_B, train_L, train_Y = encodeAll(train)
dev_W, dev_B, dev_L, dev_Y = encodeAll(dev)


# bag of words targets for the unsupervised pre-training
def bowTargets(W: torch.Tensor) -> torch.Tensor:
    t = torch.zeros(W.shape[0], voc_size, device=device)
    t.scatter_(1, W, 1.0)   # mark every word index that appears in each sentence
    t[:, 0] = 0             # ignore padding (index 0 = PAD)
    return t


train_bow = bowTargets(train_W)

# idf weights: without them the word distribution is dominated by stop words
# like "the" and the embedding would mostly encode stop word statistics
# (same idea as the subsampling of frequent words in word2vec)
df = train_bow.sum(dim=0).clamp(min=1)
idf = torch.log(train_W.shape[0] / df)
train_bow = train_bow * idf


def makeEncoder(kind: str) -> nn.Module:
    if kind == "dan":
        return DanEncoder(voc_size, len(bigram2idx)).to(device)
    return TransformerEncoder(voc_size).to(device)


def runEncoder(enc: nn.Module, W: torch.Tensor, B: torch.Tensor, L: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "dan":
        return enc(W, B, L)
    return enc(W, L)


# ---- Phase 1: unsupervised pre-training ----
#          the encoders are pre-trained UNSUPERVISED on the raw sentences
#          (no labels used). The task: from the 512 dim sentence embedding,
#          predict the word distribution of the sentence. This plays the
#          role of the Skip-Thought like task in paper section 3.1.

def pretrain(enc: nn.Module, kind: str, epochs: int) -> None:
    head = nn.Linear(SENT_DIM, voc_size).to(device)
    head_file = f"{kind}_pretrain_head.pt"
    if os.path.exists(head_file):
        head.load_state_dict(torch.load(head_file, map_location=device))

    optimizer = optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=PRETRAIN_LR)
    enc.train()

    n = train_W.shape[0]
    num_batches = (n + BATCH_SIZE - 1) // BATCH_SIZE
    for epoch in range(0, epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            emb = runEncoder(enc, train_W[idx], train_B[idx], train_L[idx], kind)
            # soft cross entropy against the word distribution of the sentence,
            # a plain BCE would collapse to "predict no words" here
            logp = torch.log_softmax(head(emb), dim=1)
            target = train_bow[idx] / train_bow[idx].sum(dim=1, keepdim=True)
            loss = -(target * logp).sum(dim=1).mean()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item()
        print(f"  pretrain epoch {epoch + 1}, loss {total / num_batches:.4f}")

    torch.save(enc.state_dict(), f"{kind}_encoder.pt")
    torch.save(head.state_dict(), head_file)


# ---- Phase 2: transfer vs from scratch ----
#          like Table 3 of the paper, we train the sentiment task with
#          different amounts of labelled data (100 ... full) and compare
#          a) transfer: pre-trained encoder frozen + small classifier head
#          b) baseline: same architecture trained from scratch on the data

# a) frozen pre-trained encoder, only a small classifier head is trained
def trainHead(enc: nn.Module, kind: str, n_examples: int) -> float:
    enc.eval()
    with torch.no_grad():   # embeddings are computed once, encoder stays frozen
        emb_train = runEncoder(enc, train_W[:n_examples], train_B[:n_examples], train_L[:n_examples], kind)
        emb_dev = runEncoder(enc, dev_W, dev_B, dev_L, kind)

    head = nn.Sequential(nn.Linear(SENT_DIM, 128), nn.ReLU(), nn.Linear(128, 2)).to(device)
    lossFn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(head.parameters(), lr=1e-3)

    y = train_Y[:n_examples]
    for epoch in range(0, HEAD_EPOCHS):
        perm = torch.randperm(n_examples)
        for i in range(0, n_examples, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            loss = lossFn(head(emb_train[idx]), y[idx])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    with torch.no_grad():
        pred = head(emb_dev).argmax(dim=1)
        return (pred == dev_Y).float().mean().item()


# b) baseline: encoder + head trained from scratch only on the n labelled examples
def trainScratch(kind: str, n_examples: int) -> float:
    enc = makeEncoder(kind)
    head = nn.Sequential(nn.Linear(SENT_DIM, 128), nn.ReLU(), nn.Linear(128, 2)).to(device)

    lossFn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=1e-3)
    enc.train()

    for epoch in range(0, SCRATCH_EPOCHS):
        perm = torch.randperm(n_examples)
        for i in range(0, n_examples, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            emb = runEncoder(enc, train_W[idx], train_B[idx], train_L[idx], kind)
            loss = lossFn(head(emb), train_Y[idx])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    enc.eval()
    with torch.no_grad():
        emb = runEncoder(enc, dev_W, dev_B, dev_L, kind)
        pred = head(emb).argmax(dim=1)
        return (pred == dev_Y).float().mean().item()


# ---- stages, results are collected in results.json ----

def loadResults() -> dict:
    if os.path.exists("results.json"):
        with open("results.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def saveResults(r: dict) -> None:
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(r, f)


def experiment(kind: str, name: str) -> None:
    enc = makeEncoder(kind)
    enc.load_state_dict(torch.load(f"{kind}_encoder.pt", map_location=device))
    results = loadResults()

    print(f"=== Transfer experiment for {name} (like Table 3) ===")
    for n in SIZES:
        key = f"{kind}_{n}"
        if key in results:
            continue   # already done, stage was resumed
        acc_t = trainHead(enc, kind, n)
        acc_s = trainScratch(kind, n)
        results[key] = [acc_t, acc_s]
        saveResults(results)
        print(f"  {n:5d} examples | transfer (frozen): {acc_t:.4f} | from scratch: {acc_s:.4f}")


def printTable() -> None:
    results = loadResults()
    lines = []
    lines.append("Dev accuracy on SST-2 for varying amounts of labelled training data")
    lines.append("(compare with Table 3 of the paper: transfer helps most with little data)")
    lines.append("")
    lines.append(f"{'Model':<34}" + "".join([f"{n:>8}" for n in SIZES]))
    for kind, name in [("dan", "USE_D"), ("transformer", "USE_T")]:
        row_t = f"{name + ' transfer (frozen)':<34}"
        row_s = f"{name + ' from scratch':<34}"
        for n in SIZES:
            acc_t, acc_s = results[f"{kind}_{n}"]
            row_t += f"{acc_t:>8.4f}"
            row_s += f"{acc_s:>8.4f}"
        lines.append(row_t)
        lines.append(row_s)

    table = "\n".join(lines)
    print("\n" + table)
    with open("results.txt", "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print("\nSaved results.txt")


def stage_dan_pre() -> None:
    print(f"\n=== Pre-training USE_D (DAN) unsupervised on {len(train)} raw sentences ===")
    enc = makeEncoder("dan")
    if os.path.exists("dan_encoder.pt"):   # resume from a saved checkpoint if present
        enc.load_state_dict(torch.load("dan_encoder.pt", map_location=device))
    pretrain(enc, "dan", DAN_PRETRAIN_EPOCHS)


def stage_tr_pre() -> None:
    print(f"\n=== Pre-training USE_T (Transformer) unsupervised on {len(train)} raw sentences ===")
    enc = makeEncoder("transformer")
    if os.path.exists("transformer_encoder.pt"):   # resume
        enc.load_state_dict(torch.load("transformer_encoder.pt", map_location=device))
    pretrain(enc, "transformer", TR_PRETRAIN_EPOCHS)


STAGES = {
    "dan_pre": stage_dan_pre,
    "dan_exp": lambda: experiment("dan", "USE_D (DAN)"),
    "tr_pre": stage_tr_pre,
    "tr_exp": lambda: experiment("transformer", "USE_T (Transformer)"),
    "table": printTable,
}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        STAGES[sys.argv[1]]()
    else:
        # full run: transformer pre-training twice = 8 epochs in total
        stage_dan_pre()
        experiment("dan", "USE_D (DAN)")
        stage_tr_pre()
        stage_tr_pre()
        experiment("transformer", "USE_T (Transformer)")
        printTable()
