import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from dataset import get_dataloader
from metrics import logloss, roc_auc
from model import DLRM


def evaluate(model, loader, device):
    model.eval()
    ys, probs = [], []
    with torch.no_grad():
        for x_num, x_cat, y in loader:
            logits = model(x_num.to(device), x_cat.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(y.numpy())
    y_true = np.concatenate(ys)
    y_prob = np.concatenate(probs)
    return roc_auc(y_true, y_prob), logloss(y_true, y_prob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_loader, train_ds = get_dataloader(f"{args.data_dir}/train.npz", args.batch_size, shuffle=True)
    val_loader, _ = get_dataloader(f"{args.data_dir}/val.npz", args.batch_size)

    model = DLRM(train_ds.vocab_size, 13, 26).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, n_samples = 0.0, 0
        for x_num, x_cat, y in train_loader:
            x_num, x_cat, y = x_num.to(device), x_cat.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x_num, x_cat), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            n_samples += len(y)
        dt = time.time() - t0
        auc, ll = evaluate(model, val_loader, device)
        print(
            f"epoch {epoch} | train_loss {total_loss / n_samples:.4f} | "
            f"val_logloss {ll:.4f} | val_auc {auc:.4f} | "
            f"{n_samples / dt:.0f} samples/s | {dt:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
