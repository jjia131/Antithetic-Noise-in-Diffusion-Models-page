from glob import glob
from PIL import Image
from typing import Callable, Optional
from torch.utils.data import DataLoader
from torchvision.datasets import VisionDataset
import os

__DATASET__ = {}

def register_dataset(name: str):
    def wrapper(cls):
        if __DATASET__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __DATASET__[name] = cls
        return cls
    return wrapper


def get_dataset(name: str, root: str, **kwargs):
    if __DATASET__.get(name, None) is None:
        raise NameError(f"Dataset {name} is not defined.")
    return __DATASET__[name](root=root, **kwargs)


def get_dataloader(dataset: VisionDataset,
                   batch_size: int, 
                   num_workers: int, 
                   train: bool):
    dataloader = DataLoader(dataset, 
                            batch_size, 
                            shuffle=train, 
                            num_workers=num_workers, 
                            drop_last=train)
    return dataloader


@register_dataset(name='ffhq')
class FFHQDataset(VisionDataset):
    def __init__(self, root: str, transforms: Optional[Callable]=None):
        super().__init__(root, transforms)

        self.fpaths = sorted(glob(root + '/**/*.png', recursive=True))
        assert len(self.fpaths) > 0, "File list is empty. Check the root."

    def __len__(self):
        return len(self.fpaths)

    def __getitem__(self, index: int):
        fpath = self.fpaths[index]
        img = Image.open(fpath).convert('RGB')
        
        if self.transforms is not None:
            img = self.transforms(img)
        
        return img


@register_dataset(name='ddim_inference')
class DDIMInferenceDataset(VisionDataset):
    def __init__(self, root: str, 
                 transforms: Optional[Callable] = None,
                 start_epoch: int = 0, 
                 end_epoch: int = 0, 
                 num_batches: int = 10):
        super().__init__(root, transforms)

        n = 69
        self.root = '<path-to-ground-truth>'
        self.folder = f'rand(seed={n+1})'  # Only use rand1
        self.file_list = [
            f'epoch{epoch}batch{batch}.png'
            for epoch in range(start_epoch, end_epoch + 1)
            for batch in range(num_batches)
        ]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index: int):
        file_name = self.file_list[index]
        path = os.path.join(self.root, self.folder, file_name)

        img = Image.open(path).convert('RGB')

        if self.transforms:
            img = self.transforms(img)

        return img
