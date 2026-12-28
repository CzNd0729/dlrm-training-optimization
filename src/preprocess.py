import os

import numpy as np
import pandas as pd

DATA_PATH = "data/criteo/criteo_1M.parquet"
OUT_DIR = "data/processed"

NUM_COLS = [f"I{i}" for i in range(1, 14)]
CAT_COLS = [f"C{i}" for i in range(1, 27)]
# ['label', 'I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'I7', 'I8', 'I9', 'I10', 'I11', 'I12', 'I13', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11', 'C12', 'C13', 'C14', 'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21', 'C22', 'C23', 'C24', 'C25', 'C26']


def main():
    df = pd.read_parquet(DATA_PATH)
    n_train = int(len(df) * 0.9)
    vocab_size = int(df[CAT_COLS].to_numpy().max()) + 1
    print(f"rows={len(df)} vocab_size={vocab_size}")
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, part in [("train", df.iloc[:n_train]), ("val", df.iloc[n_train:])]:
        np.savez(
            f"{OUT_DIR}/{name}.npz",
            x_num=part[NUM_COLS].to_numpy(np.float32),
            x_cat=part[CAT_COLS].to_numpy(np.int64),
            y=part["label"].to_numpy(np.float32),
            vocab_size=np.int64(vocab_size),
        )
        print(f"{name}: {len(part)} rows, ctr={part['label'].mean():.4f}")


if __name__ == "__main__":
    main()
