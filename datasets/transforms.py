import numpy as np
import random

from PIL import Image, ImageFilter
import torch
from torchvision import transforms as T
from torchvision.transforms import functional as F
from skimage.filters import gaussian
from scipy.ndimage import rotate
from scipy.ndimage import zoom

class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, data, is_label):
        for t in self.transforms:
            data = t(data, is_label)
        return data

class RandomFlip(object):
    def __init__(self, flip_prob=0.5):
        self.flip_prob = flip_prob

    def __call__(self, datas, is_label):
        if random.random() < self.flip_prob:
            for datai in datas:
                datai = np.fliplr(datai)
        if random.random() < self.flip_prob:
            for datai in datas:
                datai = np.flipud(datai)
        return datas

class RandomRotate(object):
    def __init__(self, rotate_prob=0.5):
        self.flip_prob = rotate_prob

    def __call__(self, datas, is_label):
        if random.random() < self.flip_prob:
            angle = random.randint(0, 359)
            for datai in datas:
                datai = rotate(datai, angle, axes=(1, 0), reshape=False, mode='nearest')
        return datas

def get_random_crop_params(origin_size, crop_size):
    max_ij = origin_size - crop_size
    i = random.randint(0, max_ij)
    j = random.randint(0, max_ij)
    return i, j


# class RandomCrop(object):
#     def __init__(self, size):
#         self.size = size

#     def __call__(self, datas, **kwargs):
#         crop_params = get_random_crop_params(datas[0], self.size, self.size)
#         for datai in datas:
#                 datai = datai[crop_params[0]:crop_params[2] ,crop_params[1]:crop_params[3], :]
#         return datas

class ScaleRandomCrop(object):
    def __init__(self, scale = 1.2):
        self.scale = scale

    def __call__(self, datas, is_label):
        origin_size = datas[0].shape[1]
        scale_size = int(origin_size*self.scale)
        crop_params = get_random_crop_params(scale_size, origin_size)
        for i in range(len(datas)):
            if is_label[i] == False:
                datas[i] = zoom(datas[i], (1, self.scale, self.scale), order=3)
                datas[i] = datas[i][:, crop_params[0]:crop_params[0]+origin_size ,crop_params[1]:crop_params[1]+origin_size]
            else:
                datas[i] = zoom(datas[i], (self.scale, self.scale), order=0)
                datas[i] = datas[i][crop_params[0]:crop_params[0]+origin_size ,crop_params[1]:crop_params[1]+origin_size]

        return datas

class RandomBlur(object):
    def __call__(self, datas, is_label):
        radius = random.random()
        for i in range(len(datas)):
            if is_label[i] == False:
                datas[i] = gaussian(datas[i], sigma=radius, preserve_range=True)
            else:
                continue
        return datas

class ToFloat(object):
    def __call__(self, datas, is_label):
        if datas[0].dtype != np.float32:
            for i in range(len(datas)):
                if is_label[i] == False:
                    datas[i] = datas[i].astype(np.float32)
                    # datas[i] = datas[i]/256.0
        return datas



class ToTensor(object):
    def __call__(self, datas, is_label):
        for i in range(len(datas)):
            if is_label[i] == False:
                datas[i] = torch.from_numpy(datas[i].astype(np.float32))
            else:
                datas[i] = torch.as_tensor(datas[i], dtype=torch.int64)
        return datas

class Normalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, datas, is_label):
        for i in range(len(datas)):
            if is_label[i] == False:
                datas[i] = F.normalize(datas[i], mean=self.mean, std=self.std)
            else:
                continue
        return datas

