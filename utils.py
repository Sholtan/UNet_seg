import os
import zipfile
from typing import Iterable, List, Optional

from kaggle.api.kaggle_api_extended import KaggleApi
import torch

import matplotlib.pyplot as plt


def download_kaggle_dataset(
    dataset_name: str,
    data_dir: str = "data",
):
    """
    dataset_name: e.g. 'tongpython/cat-and-dog'
    data_dir: local folder where data will be stored
    """
    if os.path.exists(data_dir):
        print('already exists')
        return

    os.makedirs(data_dir, exist_ok=True)

    api = KaggleApi()
    api.authenticate()

    print(f"Downloading {dataset_name}...")
    api.dataset_download_files(dataset_name, path=data_dir, unzip=True)

    print("Done.")


def print_info(x, prefix=""):
    if torch.is_tensor(x):
        print(f"{prefix}torch.Tensor | shape={tuple(x.shape)} | dtype={x.dtype} | device={x.device}")
    elif isinstance(x, np.ndarray):
        print(f"{prefix}np.ndarray | shape={x.shape} | dtype={x.dtype}")
    elif isinstance(x, (list, tuple)):
        print(f"{prefix}{type(x).__name__} | len={len(x)}")
        for i, v in enumerate(x):
            print_info(v, prefix=f"{prefix}  [{i}] ")
    else:
        print(f"{prefix}{type(x)}")
    print()

