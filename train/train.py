import json, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
 
MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
 
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).to(DEVICE)
 
class Triplets(Dataset):
    def __init__(self, path):
        self.rows = [json.loads(l) for l in open(path)]
    def __len__(self):  return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        pos = tok(r["q"], r["pos"], truncation=True, max_length=256, return_tensors="pt")
        neg = tok(r["q"], r["neg"], truncation=True, max_length=256, return_tensors="pt")
        return {k: v.squeeze(0) for k, v in pos.items()}, {k: v.squeeze(0) for k, v in neg.items()}
 
def collate(batch):
    pos = {k: torch.nn.utils.rnn.pad_sequence([b[0][k] for b in batch], batch_first=True) for k in batch[0][0]}
    neg = {k: torch.nn.utils.rnn.pad_sequence([b[1][k] for b in batch], batch_first=True) for k in batch[0][1]}
    return pos, neg
 
loader = DataLoader(Triplets("train/pairs.jsonl"), batch_size=8, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
loss_fn = torch.nn.MarginRankingLoss(margin=0.3)
 
model.train()
for epoch in range(3):
    for pos, neg in loader:
        pos = {k: v.to(DEVICE) for k, v in pos.items()}
        neg = {k: v.to(DEVICE) for k, v in neg.items()}
        s_pos = model(**pos).logits.squeeze(-1)
        s_neg = model(**neg).logits.squeeze(-1)
        target = torch.ones_like(s_pos)         # positives should rank higher
        loss = loss_fn(s_pos, s_neg, target)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"epoch {epoch} loss={loss.item():.4f}")
 
model.save_pretrained("models/reranker"); tok.save_pretrained("models/reranker")
