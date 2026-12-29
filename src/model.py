import torch
import torch.nn as nn


class DLRM(nn.Module):
    def __init__(self, vocab_size, num_numeric, num_cat, emb_dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.bottom = nn.Sequential(
            nn.Linear(num_numeric, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, emb_dim),
            nn.ReLU(),
        )
        n_pairs = (num_cat + 1) * num_cat // 2
        self.top = nn.Sequential(
            nn.Linear(n_pairs + emb_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x_num, x_cat):
        dense = self.bottom(x_num)
        emb = self.emb(x_cat)
        x = torch.cat([emb, dense[:, None, :]], dim=1)  # (B,27,16)
        p = x @ x.mT  # (B,27,27)
        idx = torch.triu_indices(x.size(1), x.size(1), offset=1)
        pair = p[:, idx[0], idx[1]]  # (B,351)
        out = torch.cat([pair, dense], dim=1)  # (B,351+16)
        return self.top(out).squeeze(1)
