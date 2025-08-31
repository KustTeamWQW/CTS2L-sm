import os
import torch
from datasets import transforms as T



# def get_dataloader(path_file, prefix_dir, is_train, batch_size, num_workers, in_c):
#     if is_train:
#         transforms = T.Compose([
#             # T.RandomFlip(),
#             # T.ScaleRandomCrop(),
#             # T.RandomBlur(),
#             T.ToTensor(),
#             # T.Normalize(mean=[0.5]*in_c, std=[0.5]*in_c)
#         ])
#         # transforms = None
#     else:
#         transforms = T.Compose([
#             T.ToTensor(),
#             # T.ToFloat(),
#             # T.Normalize(mean=[0.5]*in_c, std=[0.5]*in_c)
#         ])

#     with open(path_file, 'r') as file:
#         data_paths = [line.strip() for line in file.readlines()]

    
#     from datasets.Multitemporal import MTDataSet as DataSet
#     # from datasets.Multitemporal import SRDataSet as DataSet
        
#     dataset = DataSet(data_paths, transform=transforms ,prefix_dir=prefix_dir)

#     data_loader = torch.utils.data.DataLoader(
#         dataset,
#         batch_size=batch_size,
#         shuffle = True,
#         num_workers=num_workers if batch_size>num_workers else batch_size,
#         pin_memory=True,
#         drop_last=True if is_train else False,
#     ) 

#     return data_loader

def get_dataloader(path_file, prefix_dir, is_train, batch_size, num_workers, in_c):
    if is_train:
        transforms = T.Compose([
            # T.RandomFlip(),
            # T.ScaleRandomCrop(),
            # T.RandomBlur(),
            T.ToTensor(),
            # T.ToFloat(),
            T.Normalize(mean=[0.5]*in_c, std=[0.5]*in_c)
        ])
        # transforms = None
    else:
        transforms = T.Compose([
            T.ToTensor(),
            # T.ToFloat(),
            T.Normalize(mean=[0.5]*in_c, std=[0.5]*in_c)
        ])

    with open(path_file, 'r') as file:
        data_paths = [line.strip() for line in file.readlines()]

    
    # from datasets.Multitemporal import MTDataSet as DataSet
    # from datasets.Multitemporal import SRDataSet as DataSet
        
    dataset = DataSet(data_paths, transform=transforms ,prefix_dir=prefix_dir)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle = True,
        num_workers=num_workers if batch_size>num_workers else batch_size,
        pin_memory=True,
        drop_last=True if is_train else False,
    ) 

    return data_loader

