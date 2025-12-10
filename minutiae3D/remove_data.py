import os
import numpy as np
from tqdm import tqdm

# 初始化一个空列表用于存储所有的.npy文件路径
npy_files = []

# 遍历'corr_numpy'文件夹及其子文件夹，并收集所有.npy文件的路径
for root, dirs, files in os.walk('./corr_numpy/'):
    for file in files:
        if file.endswith('.npy'):
            npy_files.append(os.path.join(root, file))

# 对收集到的所有.npy文件进行处理
for file_path in tqdm(npy_files):
    data = np.load(file_path)
    if data.shape[0] < 6:
        os.remove(file_path)