# train.py
import argparse
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import numpy as np, bisect
from tqdm import tqdm

from models.din import DIN
from models.ncf import NCF
from models.widedeep import WideAndDeep

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['din', 'ncf', 'widedeep'], required=True)
    p.add_argument('--data_dir', required=True)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--embed_dim', type=int, default=32)
    p.add_argument('--max_seq_len', type=int, default=50)
    return p.parse_args()

class BehaviorDataset(Dataset):
    def __init__(self, df):
        self.u = torch.tensor(df['user'].values, dtype=torch.long)
        self.i = torch.tensor(df['item'].values, dtype=torch.long)
        self.y = torch.tensor(df['label'].values, dtype=torch.float)
    def __len__(self): return len(self.u)
    def __getitem__(self, idx): return self.u[idx], self.i[idx], self.y[idx]

class LazyBehaviorSequenceDataset(Dataset):
    def __init__(self, df, max_seq_len):
        user_arr = df['user'].values
        item_arr = df['item'].values
        label_arr = df['label'].values
        time_arr = df['timestamp'].values

        idx_sort = np.lexsort((time_arr, user_arr))
        self.user_arr = user_arr[idx_sort]
        self.item_arr = item_arr[idx_sort]
        self.label_arr = label_arr[idx_sort]

        users, start_idxs, counts = np.unique(
            self.user_arr, return_index=True, return_counts=True
        )
        self.user_ids = users.tolist()
        self.start_idxs = start_idxs.tolist()
        self.counts = (counts - 1).clip(min=0).tolist()
        self.seq_len = max_seq_len
        self.cum_counts = np.cumsum([0] + self.counts).astype(int)

    def __len__(self): return int(self.cum_counts[-1])

    def __getitem__(self, idx):
        u_block = bisect.bisect_right(self.cum_counts, idx) - 1
        offset = idx - self.cum_counts[u_block]
        base = self.start_idxs[u_block]

        pos = base + offset + 1
        hist = self.item_arr[base:pos]
        if len(hist) < self.seq_len:
            pad = np.zeros(self.seq_len - len(hist), dtype=int)
            hist = np.concatenate([pad, hist])
        else:
            hist = hist[-self.seq_len:]

        return (
            torch.tensor(self.user_ids[u_block], dtype=torch.long),
            torch.tensor(hist, dtype=torch.long),
            torch.tensor(self.item_arr[pos], dtype=torch.long),
            torch.tensor(self.label_arr[pos], dtype=torch.float),
        )

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total, loss_sum = 0, 0.0

    for batch_idx, batch in enumerate(loader):
        optimizer.zero_grad()

        if len(batch) == 4:
            u, h, t, y = [b.to(device) for b in batch]
            logits = model(u, h, t)
        else:
            u, itm, y = [b.to(device) for b in batch]
            logits = model(u, itm)

        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total += y.size(0)
        loss_sum += loss.item() * y.size(0)

        if batch_idx % 20 == 0:
            print(f"[Train] Batch {batch_idx}/{len(loader)} - Loss: {loss.item():.4f}")

    return loss_sum / total

def eval_model(model, loader, device):
    model.eval()
    ys, ps = [], []

    for batch_idx, batch in enumerate(loader):
        with torch.no_grad():
            if len(batch) == 4:
                u, h, t, y = [b.to(device) for b in batch]
                logits = model(u, h, t)
            else:
                u, itm, y = [b.to(device) for b in batch]
                logits = model(u, itm)

            prob = torch.sigmoid(logits).cpu().numpy()

        ys += y.cpu().numpy().tolist()
        ps += prob.tolist()

        if batch_idx % 10 == 0:
            print(f"[Eval] Batch {batch_idx}/{len(loader)}")

    auc = roc_auc_score(ys, ps)
    preds = [1 if p >= 0.5 else 0 for p in ps]
    acc = accuracy_score(ys, preds)
    f1 = f1_score(ys, preds)
    return auc, acc, f1

def main():
    args = parse_args()

    print("[INFO] Reading 10% of train/test datasets...")
    train_df = pd.read_csv(f"{args.data_dir}/train.csv")\
                .sample(frac=0.10, random_state=42)
    test_df = pd.read_csv(f"{args.data_dir}/test.csv")\
               .sample(frac=0.10, random_state=42)

    all_ids = pd.concat([train_df, test_df])
    num_users = int(all_ids['user'].max() + 1)
    num_items = int(all_ids['item'].max() + 1)

    if args.model == 'din':
        print("[INFO] Initializing DIN Dataset...")
        train_ds = LazyBehaviorSequenceDataset(train_df, args.max_seq_len)
        test_ds = LazyBehaviorSequenceDataset(test_df, args.max_seq_len)
        model = DIN(num_users, num_items, args.embed_dim, args.max_seq_len)
    elif args.model == 'ncf':
        print("[INFO] Initializing NCF Dataset...")
        train_ds = BehaviorDataset(train_df)
        test_ds = BehaviorDataset(test_df)
        model = NCF(num_users, num_items, args.embed_dim)
    else:
        print("[INFO] Initializing Wide & Deep Dataset...")
        train_ds = BehaviorDataset(train_df)
        test_ds = BehaviorDataset(test_df)
        model = WideAndDeep(num_users, num_items, args.embed_dim)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        print(f"\n[INFO] Starting Epoch {epoch}/{args.epochs}")
        loss = train_epoch(model, train_loader, criterion, optimizer, device)
        auc, acc, f1 = eval_model(model, test_loader, device)
        print(f"[RESULT] Loss: {loss:.4f}  AUC: {auc:.4f}  Acc: {acc:.4f}  F1: {f1:.4f}")

        # Save model after every epoch
        torch.save(model.state_dict(), f"{args.model}_epoch{epoch}.pt")
        print(f"[INFO] Saved model checkpoint: {args.model}_epoch{epoch}.pt")

if __name__ == "__main__":
    main()
