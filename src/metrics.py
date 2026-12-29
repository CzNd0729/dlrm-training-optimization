import numpy as np


def roc_auc(y_true, y_score):
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(y_score, kind="mergesort")
    sorted_score = y_score[order]
    sorted_y = y_true[order]

    # 并列分数取平均 rank
    _, inv, counts = np.unique(sorted_score, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    starts = ends - counts
    avg_rank = (starts + ends + 1) / 2.0
    ranks = avg_rank[inv]

    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    return float((ranks[sorted_y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def logloss(y_true, y_prob, eps=1e-7):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob)))
