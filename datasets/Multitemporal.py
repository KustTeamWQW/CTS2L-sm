import torch
import os
from torch.utils.data import Dataset
import numpy as np

class MTDataSet(Dataset):
    def __init__(self, datas_path, transform=None, prefix_dir=None):
        self.datas_path = datas_path
        self.transform = transform
        self.prefix_dir = prefix_dir

    def __len__(self):
        return len(self.datas_path)
    
    def __getitem__(self, item):
        data_paths = self.datas_path[item].split(' ')
        imgs = []
        for path in data_paths:
            imgs.append(np.load(os.path.join(self.prefix_dir, path)))
        
        if self.transform is not None:
            imgs = self.transform(data=imgs, is_label=[False, True, True]*(len(imgs)//3))
        return imgs

    @staticmethod
    def collate_fn(batch):
        imgs = tuple(zip(*batch))
        for img in imgs:
            img = torch.stack(img, dim=0)
        return imgs


class SRDataSet(Dataset):
    def __init__(self, datas_path, transform=None, prefix_dir=None):
        self.datas_path = datas_path
        self.transform = transform
        self.prefix_dir = prefix_dir

    def __len__(self):
        return len(self.datas_path)
    
    def __getitem__(self, item):
        data_paths = self.datas_path[item].split(' ')
        imgs = []
        for path in data_paths:
            imgs.append(np.load(os.path.join(self.prefix_dir, path)))
        
        if self.transform is not None:
            imgs = self.transform(data=imgs, is_label=[False, True]*len(imgs))
        return imgs

    @staticmethod
    def collate_fn(batch):
        imgs = tuple(zip(*batch))
        for img in imgs:
            img = torch.stack(img, dim=0)
        return imgs