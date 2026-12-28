import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class CriteoDataset(Dataset):
    def __init__(self, path):
        data = np.load(path)
        self.x_num = torch.from_numpy(data["x_num"])
        self.x_cat = torch.from_numpy(data["x_cat"])
        self.y = torch.from_numpy(data["y"])
        self.vocab_size = int(data["vocab_size"])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x_num[index], self.x_cat[index], self.y[index]


def get_dataloader(path, batch_size, shuffle=False):
    dataset = CriteoDataset(path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader, dataset
