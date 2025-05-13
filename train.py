# train.py

import argparse, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd, numpy as np, bisect
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, confusion_matrix

# ---- your models ----
from models.din import DIN
from models.ncf import NCF
from models.widedeep import WideAndDeep
from models.click_cem import ClickCEM

# --------------------------------------------------
# CLI
# --------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model',
                   choices=['din','ncf','widedeep','clickcem'],
                   required=True)
    p.add_argument('--data_dir',     default='processed')
    p.add_argument('--batch_size',   type=int,   default=512)
    p.add_argument('--epochs',       type=int,   default=5)
    p.add_argument('--lr',           type=float, default=1e-3)
    p.add_argument('--embed_dim',    type=int,   default=32)
    p.add_argument('--max_seq_len',  type=int,   default=20)
    p.add_argument('--dropout',      type=float, default=0.2,
                   help="dropout for NCF/WideDeep")
    p.add_argument('--weight_decay', type=float, default=0.0,
                   help="L2 weight decay")
    p.add_argument('--patience',     type=int,   default=2,
                   help="early-stop patience on val AUC")
    return p.parse_args()

# --------------------------------------------------
# Datasets
# --------------------------------------------------
class BehaviorDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.u = torch.tensor(df['user'].values, dtype=torch.long)
        self.i = torch.tensor(df['item'].values, dtype=torch.long)
        self.y = torch.tensor(df['label'].values, dtype=torch.float32)
    def __len__(self): return len(self.u)
    def __getitem__(self, idx):
        return self.u[idx], self.i[idx], self.y[idx]

class LazyBehaviorSequenceDataset(Dataset):
    """DIN on-the-fly history."""
    def __init__(self, df: pd.DataFrame, max_len: int):
        self.seq_len = max_len
        arr = df[['user','item','label','time_stamp','category']].values.T
        user, item, lab, ts, cat = arr
        order = np.lexsort((ts, user))
        self.u, self.i, self.l, self.t, self.cat = (
            user[order], item[order], lab[order],
            ts[order], cat[order]
        )
        u_u, u_s, cnt = np.unique(self.u, return_index=True, return_counts=True)
        self.users, self.starts, self.cntm1 = u_u, u_s, (cnt-1).clip(min=0)
        self.cum = np.cumsum(np.r_[0, self.cntm1])
    def __len__(self): return int(self.cum[-1])
    def __getitem__(self, idx):
        b = bisect.bisect_right(self.cum, idx) - 1
        offset = idx - self.cum[b]
        base   = self.starts[b]
        pos    = base + offset + 1
        hist   = self.i[base:pos]
        hl     = len(hist)
        if hl < self.seq_len:
            hist = np.pad(hist, (self.seq_len-hl, 0))
        else:
            hist = hist[-self.seq_len:]
        return (
            torch.tensor(self.u[base], dtype=torch.long),
            torch.tensor(hist,       dtype=torch.long),
            torch.tensor(hl,         dtype=torch.long),
            torch.tensor(self.i[pos],dtype=torch.long),
            torch.tensor(self.cat[pos],dtype=torch.long),
            torch.tensor(self.l[pos],dtype=torch.float32),
        )

# --------------------------------------------------
# Train / Eval
# --------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device,
              train=True, print_every=20):
    if train: model.train()
    else:     model.eval()

    all_preds, all_labels = [], []
    running_loss, n = 0.0, 0

    for step, batch in enumerate(loader):
        # unpack
        if isinstance(model, DIN):
            u, hist, hl, it, cat, y = [b.to(device) for b in batch]
            logits = model(u, hist, hl, it, cat)
        elif isinstance(model, ClickCEM):
            u, it, y = [b.to(device) for b in batch]
            logits, u_z, i_z = model(u, it)
        else:
            u, it, y = [b.to(device) for b in batch]
            logits = model(u, it)

        # BCE loss on logits
        loss = criterion(logits, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        prob = torch.sigmoid(logits).detach().cpu().numpy()
        lbl  = y.detach().cpu().numpy()
        all_preds.append(prob)
        all_labels.append(lbl)

        running_loss += loss.item() * y.size(0)
        n += y.size(0)

        if step % print_every == 0:
            if lbl.min()!=lbl.max():
                ba = roc_auc_score(lbl, prob)
                bp = (prob>=0.5).astype(int)
                bf = f1_score(lbl, bp)
                ac = accuracy_score(lbl, bp)
                print(f"[Batch {step:4d}] loss={loss.item():.4f}"
                      f"  AUC={ba:.3f}  F1={bf:.3f}  Acc={ac:.3f}")
            else:
                print(f"[Batch {step:4d}] loss={loss.item():.4f}  (one-class)")

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    binp   = (preds>=0.5).astype(int)

    epoch_loss = running_loss / n
    epoch_auc  = roc_auc_score(labels, preds)
    epoch_f1   = f1_score(labels, binp)
    epoch_acc  = accuracy_score(labels, binp)

    cm = confusion_matrix(labels, binp)
    prec = cm[1,1]/(cm[0,1]+cm[1,1]+1e-9)
    rec  = cm[1,1]/(cm[1,0]+cm[1,1]+1e-9)
    print(" Confusion:", cm.tolist())
    print(f"  Precision={prec:.4f}  Recall={rec:.4f}")

    return epoch_loss, epoch_auc, epoch_acc, epoch_f1

# --------------------------------------------------
def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("[Device]", device)

    # vocab from full train
    full = pd.read_csv(f"{args.data_dir}/train.csv")
    num_u = int(full['user'].max())+1
    num_i = int(full['item'].max())+1
    num_c = int(full['category'].max())+1

    # 10% subsample
    train_df = full.sample(frac=0.10, random_state=42)
    test_df  = pd.read_csv(f"{args.data_dir}/test.csv")\
                  .sample(frac=0.10, random_state=42)
    print(f" users={num_u}, items={num_i}, cates={num_c}")
    print(f" 10% subsample → train={len(train_df)}  test={len(test_df)}\n")

    # pick dataset + model
    if args.model=='din':
        train_ds = LazyBehaviorSequenceDataset(train_df,  args.max_seq_len)
        test_ds  = LazyBehaviorSequenceDataset(test_df,   args.max_seq_len)
        model = DIN(num_u, num_i, num_c,
                    emb_dim=args.embed_dim,
                    max_seq_len=args.max_seq_len)
    elif args.model=='ncf':
        train_ds = BehaviorDataset(train_df)
        test_ds  = BehaviorDataset(test_df)
        model = NCF(num_u, num_i,
                    emb_dim=args.embed_dim,
                    mlp_layers=[128,64,32],
                    dropout=args.dropout)
    elif args.model=='widedeep':
        train_ds = BehaviorDataset(train_df)
        test_ds  = BehaviorDataset(test_df)
        model = WideAndDeep(num_u, num_i,
                            embed_dim=args.embed_dim,
                            deep_layers=[128,64],
                            dropout=args.dropout)
    else:  # clickcem
        train_ds = BehaviorDataset(train_df)
        test_ds  = BehaviorDataset(test_df)
        model = ClickCEM(num_u, num_i,
                         embed_dim=args.embed_dim)

    train_loader = DataLoader(train_ds,
                              batch_size=args.batch_size,
                              shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,
                              batch_size=args.batch_size,
                              shuffle=False, num_workers=0)

    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=args.patience,
        factor=0.5
    )
    criterion = nn.BCEWithLogitsLoss()

    best_auc, stale = 0.0, 0

    for ep in range(1, args.epochs+1):
        print(f"\n=== Epoch {ep}/{args.epochs} ===")
        tr_loss, tr_auc, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        va_loss, va_auc, va_acc, va_f1 = run_epoch(
            model, test_loader,  criterion, optimizer, device, train=False
        )

        print(f"[Epoch {ep}] "
              f"Train: loss={tr_loss:.4f} AUC={tr_auc:.4f} F1={tr_f1:.4f} Acc={tr_acc:.4f}\n"
              f"         Val:   loss={va_loss:.4f} AUC={va_auc:.4f} F1={va_f1:.4f} Acc={va_acc:.4f}")

        scheduler.step(va_loss)

        if va_auc > best_auc + 1e-4:
            best_auc, stale = va_auc, 0
            torch.save(model.state_dict(), f"{args.model}_best.pt")
            print("  (saved new best)")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early-stopping (no AUC ↑ in {args.patience} epochs).")
                break

if __name__=="__main__":
    main()
