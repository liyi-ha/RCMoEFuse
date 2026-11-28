# -*- coding: utf-8 -*-
import torch.utils.data as Data
import h5py
import numpy as np
import torch


class H5Dataset(Data.Dataset):
    """
    H5Dataset 修改版:
        - 完全兼容原版接口:不传参时 __getitem__ 返回 (VIS, IR)
        - 若 H5 中包含 'label_patchs' 组,自动启用 region-aware 模式,
          返回 (VIS, IR, label_map, num_regions)
        - 训练脚本通过返回 tuple 长度自动判断模式

    H5 结构(由修改后的 dataprocessing.py 生成):
        /ir_patchs/<idx>:    (1, 128, 128) float
        /vis_patchs/<idx>:   (1, 128, 128) float
        /label_patchs/<idx>: (128, 128) int16   ← 可选,有则启用 region-aware
    """

    def __init__(self, h5file_path, force_disable_mask=False):
        """
        Args:
            h5file_path:         H5 文件路径
            force_disable_mask:  即使 H5 含 label_patchs 也强制走 baseline 模式
                                  (用于训练 baseline 对照实验)
        """
        self.h5file_path = h5file_path

        h5f = h5py.File(h5file_path, 'r')
        self.keys = list(h5f['ir_patchs'].keys())

        # 自动检测是否含 label_patchs
        if force_disable_mask:
            self.has_label = False
        else:
            self.has_label = 'label_patchs' in h5f and len(h5f['label_patchs'].keys()) > 0

        h5f.close()

        if self.has_label:
            print(f"[H5Dataset] {h5file_path}: 检测到 label_patchs → 启用 region-aware 模式")
        else:
            print(f"[H5Dataset] {h5file_path}: 无 label_patchs → baseline 模式")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        h5f = h5py.File(self.h5file_path, 'r')
        key = self.keys[index]

        IR = np.array(h5f['ir_patchs'][key])  # (1, H, W) float
        VIS = np.array(h5f['vis_patchs'][key])  # (1, H, W) float

        if not self.has_label:
            h5f.close()
            return torch.Tensor(VIS), torch.Tensor(IR)

        # ===== Region-aware 模式:额外加载 label_map =====
        label_map = np.array(h5f['label_patchs'][key])  # (H, W) int16
        h5f.close()

        # 重新编号:patch 切割可能让某些 region_id 消失,需要 compact
        # 例如:原图区域 ID = [1,2,3,4,5,6],某 patch 只覆盖到 [2, 5],
        # 重编号后变成 [1, 2],避免 dataset 间索引混乱
        unique_ids = np.unique(label_map)
        unique_ids = unique_ids[unique_ids > 0]  # 排除 0(未分配)

        compact_label = np.zeros_like(label_map, dtype=np.int64)
        for new_id, old_id in enumerate(unique_ids, start=1):
            compact_label[label_map == old_id] = new_id
        # 0 仍保留为 0(代表未分配像素,训练时会兜底)

        num_regions = int(len(unique_ids))

        # 处理边界情况:patch 全 0(没切到任何区域)
        if num_regions == 0:
            compact_label = np.ones_like(label_map, dtype=np.int64)
            num_regions = 1

        return (
            torch.Tensor(VIS),
            torch.Tensor(IR),
            torch.from_numpy(compact_label).long(),
            num_regions,
        )