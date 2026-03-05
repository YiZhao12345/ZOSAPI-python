import scipy.io as sio
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 在 import pyplot 之前设置
import matplotlib.pyplot as plt

data = sio.loadmat(r'C:\Users\25313\Documents\Zemax\ZOS-API Projects\MATLABStandaloneApplication7\UDA_all.mat', squeeze_me=True, struct_as_record=False)

mask1_raw = data['mask1']
F0_raw    = data['F0']
Z_UDA_raw = data['Z_UDA']

n_total = mask1_raw.shape[0]  # 19，但最后一个是空的

# ============================================================
# 过滤掉空元素，只保留有效的18个子镜
# ============================================================
valid_idx = [i for i in range(n_total) if F0_raw[i].size > 0]
n_segments = len(valid_idx)
print(f"有效子镜数量: {n_segments}（跳过索引: {[i for i in range(n_total) if i not in valid_idx]}）")

# mask1：18个有效子镜掩码
masks_list = [mask1_raw[i].astype(bool) for i in valid_idx]

# F0：(18, 37) 系数矩阵
F0_list   = [F0_raw[i].astype(float).ravel() for i in valid_idx]
F0_matrix = np.vstack(F0_list)

# Z_UDA：18个子镜 × 37个基底
Z_UDA_list = []
for i in valid_idx:
    Z_UDA_list.append([Z_UDA_raw[i][j].astype(float) for j in range(37)])

print("✅ 加载完成")
print(f"  masks_list : {len(masks_list)} 个, shape={masks_list[0].shape}")
print(f"  F0_matrix  : {F0_matrix.shape}")
print(f"  Z_UDA_list : {len(Z_UDA_list)} 个子镜, 每个 {len(Z_UDA_list[0])} 个基底")