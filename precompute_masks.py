# -*- coding: utf-8 -*-
"""
SAM2 离线 Mask 预计算脚本
========================

用法:
    # 1. 预计算 mask
    python precompute_masks.py \
        --dataset_root ./MSRS_train \
        --out_dir ./MSRS_masks_train \
        --sam2_ckpt ./sam2_hiera_large.pt

    # 2. 验证(随机抽 20 张可视化)
    python precompute_masks.py \
        --mode visualize \
        --dataset_root ./MSRS_train \
        --out_dir ./MSRS_masks_train \
        --vis_dir ./mask_vis

    # 3. 训练时加载(在 dataset.py 中)
    from precompute_masks import load_label_map
    label_map = load_label_map(mask_path)
    # 需要某区域:mask_i = (label_map == i)

存储格式:
    每张图对应一个 .npz 文件,包含:
        - label_map: int16 数组 (H, W),每像素值为区域 ID
        - num_regions: int,区域总数
        - region_areas: List[int],各区域像素数(按 ID 顺序)

设计决策(配合论文一 K=3 路由):
    - max_regions=10:K=3 路由场景下的合理上限,避免过细分区导致小区域
      签名计算不稳定 + 训练循环过慢。
    - summary 中额外输出面积分布统计,供论文 figure 使用。
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import cv2
import torch
from tqdm import tqdm


# ============================================================
# 1. SAM2 模型加载
# ============================================================

def build_sam2_generator(ckpt_path: str, device: str = 'cuda'):
    """
    构建 SAM2 的 AutomaticMaskGenerator
    若 SAM2 包未安装会给出明确提示
    """
    try:
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except ImportError:
        raise ImportError(
            "未检测到 sam2 包,请先安装:\n"
            "  pip install git+https://github.com/facebookresearch/segment-anything-2.git\n"
            "并下载权重:\n"
            "  wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"
        )

    # 配置文件路径(包内自带)
    model_cfg = "configs/sam2/sam2_hiera_l.yaml"  # original SAM 2 Hiera-L checkpoint
    sam2_model = build_sam2(model_cfg, ckpt_path, device=device)

    # generator = SAM2AutomaticMaskGenerator(
    #     model=sam2_model,
    #     points_per_side=32,          # 采样网格密度,32对480x640足够
    #     pred_iou_thresh=0.86,        # 预测 IoU 阈值
    #     stability_score_thresh=0.92, # 稳定性阈值
    #     crop_n_layers=0,             # 不做多尺度裁剪(快)
    #     min_mask_region_area=400,    # 最小 mask 面积(像素)
    # )
    generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=48,  # 原 32,加密采样
        pred_iou_thresh=0.75,  # 原 0.86,降低门槛
        stability_score_thresh=0.85,  # 原 0.92,降低门槛
        crop_n_layers=0,
        min_mask_region_area=200,  # 原 400,允许小块
    )
    return generator


# ============================================================
# 2. 单张图像的 mask 提取与后处理(核心)
# ============================================================

def generate_label_map(
    vis_path: str,
    ir_path: str,
    generator,
    max_regions: int = 10,
    min_area: int = 400,
    ir_check: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    对单对图像生成 label map

    返回:
        label_map: int16 (H, W),0=未分配,1..N=区域ID
        meta: 元数据字典
    """
    # 加载图像
    I_VIS_bgr = cv2.imread(vis_path)
    if I_VIS_bgr is None:
        raise ValueError(f"无法读取 {vis_path}")
    I_VIS = cv2.cvtColor(I_VIS_bgr, cv2.COLOR_BGR2RGB)
    I_IR = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)

    H, W = I_VIS.shape[:2]

    # 在可见光图上跑 SAM2
    raw_masks = generator.generate(I_VIS)
    # raw_masks: List[Dict],每个 dict 有 'segmentation', 'area', 'predicted_iou', ...

    # ========= 后处理:筛选 + 红外校验 =========
    candidates = []
    for m in raw_masks:
        if m['area'] < min_area:
            continue

        if ir_check:
            seg = m['segmentation']
            ir_local = I_IR[seg]
            # 红外完全均匀且亮度接近全局均值 → 可能是 SAM2 的错误分割
            if ir_local.std() < 2.0 and abs(ir_local.mean() - I_IR.mean()) < 5:
                continue

        candidates.append(m)

    # ========= 解决重叠:按 area 降序,后来者不能覆盖已分配像素 =========
    candidates.sort(key=lambda x: x['area'], reverse=True)

    label_map = np.zeros((H, W), dtype=np.int16)  # 0 = 未分配
    assigned = np.zeros((H, W), dtype=bool)
    region_areas = []
    next_id = 1

    for m in candidates:
        if next_id > max_regions:
            break

        seg = m['segmentation'] & ~assigned  # 减去已分配区域
        area = int(seg.sum())

        if area < min_area:
            continue

        label_map[seg] = next_id
        assigned |= seg
        region_areas.append(area)
        next_id += 1

    # ========= 未分配区域作为最后一个 "background" 区 =========
    unassigned = ~assigned
    if unassigned.sum() > min_area:
        label_map[unassigned] = next_id
        region_areas.append(int(unassigned.sum()))
        next_id += 1
    elif unassigned.sum() > 0:
        # 太小,合并到面积最大的相邻区域(简化:合到 ID=1)
        label_map[unassigned] = 1
        region_areas[0] += int(unassigned.sum())

    meta = {
        'num_regions': len(region_areas),
        'region_areas': region_areas,
        'image_size': [H, W],
        'raw_mask_count': len(raw_masks),
        'kept_after_filter': len(candidates),
    }

    return label_map, meta


# ============================================================
# 3. 批量预计算主循环(含断点续跑)
# ============================================================

def precompute_dataset(
    dataset_root: str,
    out_dir: str,
    sam2_ckpt: str,
    vis_subdir: str = 'vi',
    ir_subdir: str = 'ir',
    image_ext: Tuple[str, ...] = ('.png', '.jpg', '.jpeg', '.bmp'),
    max_regions: int = 10,
    min_area: int = 400,
    device: str = 'cuda',
):
    """
    批量处理整个数据集
    """
    dataset_root = Path(dataset_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vis_dir = dataset_root / vis_subdir
    ir_dir = dataset_root / ir_subdir

    if not vis_dir.exists() or not ir_dir.exists():
        raise ValueError(
            f"目录结构错误,期望:\n"
            f"  {dataset_root}/{vis_subdir}/*.png\n"
            f"  {dataset_root}/{ir_subdir}/*.png"
        )

    # 收集所有图像文件名
    vis_files = sorted([
        f for f in vis_dir.iterdir()
        if f.suffix.lower() in image_ext
    ])
    print(f"[Info] 找到 {len(vis_files)} 对图像")

    # 断点续跑:跳过已完成的
    to_process = []
    skipped = 0
    for vp in vis_files:
        out_path = out_dir / (vp.stem + '.npz')
        if out_path.exists():
            skipped += 1
            continue
        ir_path = ir_dir / vp.name
        if not ir_path.exists():
            print(f"[Warn] 跳过 {vp.name}:找不到对应 IR 图")
            continue
        to_process.append((vp, ir_path, out_path))

    print(f"[Info] 已存在 {skipped} 个,本次需处理 {len(to_process)} 个")

    if len(to_process) == 0:
        print("[Info] 全部已完成,如需重跑请先删除 out_dir")
        return

    # 加载 SAM2
    print(f"[Info] 加载 SAM2 模型到 {device}...")
    generator = build_sam2_generator(sam2_ckpt, device=device)

    # 统计信息
    stats = {
        'success': 0, 'failed': 0,
        'total_regions': 0,
        'min_regions': 999, 'max_regions': 0,
        'failed_files': [],
    }
    # 全局区域面积收集(用于论文 figure)
    all_areas = []

    start_time = time.time()

    # 主循环
    for vp, ir_path, out_path in tqdm(to_process, desc="SAM2 mask"):
        try:
            label_map, meta = generate_label_map(
                str(vp), str(ir_path), generator,
                max_regions=max_regions, min_area=min_area,
            )

            # 保存(np.savez_compressed 自动压缩,体积比 raw 小 50-80%)
            np.savez_compressed(
                out_path,
                label_map=label_map,
                num_regions=meta['num_regions'],
                region_areas=np.array(meta['region_areas'], dtype=np.int32),
            )

            stats['success'] += 1
            stats['total_regions'] += meta['num_regions']
            stats['min_regions'] = min(stats['min_regions'], meta['num_regions'])
            stats['max_regions'] = max(stats['max_regions'], meta['num_regions'])
            all_areas.extend(meta['region_areas'])

        except Exception as e:
            stats['failed'] += 1
            stats['failed_files'].append(str(vp.name))
            print(f"\n[Error] 处理 {vp.name} 失败: {e}")
            # 不中断,继续下一张
            continue

    elapsed = time.time() - start_time
    avg_regions = stats['total_regions'] / max(stats['success'], 1)

    # 区域面积分布(供论文 figure 使用)
    if all_areas:
        area_arr = np.array(all_areas, dtype=np.int64)
        area_dist = {
            'mean':                  float(area_arr.mean()),
            'median':                float(np.median(area_arr)),
            'min':                   int(area_arr.min()),
            'max':                   int(area_arr.max()),
            'percentile_25':         float(np.percentile(area_arr, 25)),
            'percentile_75':         float(np.percentile(area_arr, 75)),
            'total_regions_recorded': int(area_arr.size),
        }
    else:
        area_dist = {}

    # 输出统计 + 保存日志
    summary = {
        'dataset_root': str(dataset_root),
        'out_dir': str(out_dir),
        'total_pairs': len(vis_files),
        'success': stats['success'],
        'failed': stats['failed'],
        'failed_files': stats['failed_files'],
        'elapsed_seconds': round(elapsed, 2),
        'avg_regions_per_image': round(avg_regions, 2),
        'min_regions': stats['min_regions'],
        'max_regions': stats['max_regions'],
        'area_distribution': area_dist,
        'config': {
            'max_regions': max_regions,
            'min_area': min_area,
        }
    }

    log_path = out_dir / '_summary.json'
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] 用时 {elapsed:.1f}s")
    print(f"  成功: {stats['success']},失败: {stats['failed']}")
    print(f"  平均每张 {avg_regions:.1f} 个区域(min={stats['min_regions']}, max={stats['max_regions']})")
    if area_dist:
        print(f"  区域面积: median={area_dist['median']:.0f}, "
              f"p25={area_dist['percentile_25']:.0f}, "
              f"p75={area_dist['percentile_75']:.0f} px")
    print(f"  日志: {log_path}")

    if stats['failed'] > 0:
        print(f"  ⚠ 失败列表见 _summary.json")


# ============================================================
# 4. 可视化验证(必做!)
# ============================================================

def visualize_samples(
    dataset_root: str,
    mask_dir: str,
    vis_dir: str,
    n_samples: int = 20,
    vis_subdir: str = 'vi',
    ir_subdir: str = 'ir',
    seed: int = 42,
):
    """
    随机抽样可视化 mask 质量
    生成三联图:VIS | IR | VIS+mask 叠色
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    dataset_root = Path(dataset_root)
    mask_dir = Path(mask_dir)
    vis_out_dir = Path(vis_dir)
    vis_out_dir.mkdir(parents=True, exist_ok=True)

    all_masks = sorted([f for f in mask_dir.glob('*.npz')])
    if len(all_masks) == 0:
        print(f"[Error] {mask_dir} 中没有 .npz 文件")
        return

    rng = np.random.default_rng(seed)
    samples = rng.choice(all_masks, size=min(n_samples, len(all_masks)), replace=False)

    print(f"[Info] 可视化 {len(samples)} 张样本到 {vis_out_dir}")

    for npz_path in tqdm(samples, desc="visualize"):
        stem = npz_path.stem

        # 找原图(可能是 .png/.jpg/.bmp)
        vis_path = None
        ir_path = None
        for ext in ('.png', '.jpg', '.jpeg', '.bmp'):
            vp = dataset_root / vis_subdir / (stem + ext)
            if vp.exists():
                vis_path = vp
                break
        for ext in ('.png', '.jpg', '.jpeg', '.bmp'):
            ip = dataset_root / ir_subdir / (stem + ext)
            if ip.exists():
                ir_path = ip
                break

        if vis_path is None or ir_path is None:
            continue

        I_VIS = cv2.cvtColor(cv2.imread(str(vis_path)), cv2.COLOR_BGR2RGB)
        I_IR = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)

        data = np.load(npz_path)
        label_map = data['label_map']
        num_regions = int(data['num_regions'])

        # 用 tab20 配色生成叠色图
        cmap = cm.get_cmap('tab20', max(num_regions + 1, 20))
        color_overlay = np.zeros_like(I_VIS)
        for rid in range(1, num_regions + 1):
            mask = (label_map == rid)
            rgb = (np.array(cmap(rid)[:3]) * 255).astype(np.uint8)
            color_overlay[mask] = rgb

        # alpha 混合
        alpha = 0.5
        overlay = (I_VIS * (1 - alpha) + color_overlay * alpha).astype(np.uint8)

        # 画三联图
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(I_VIS); axes[0].set_title('Visible'); axes[0].axis('off')
        axes[1].imshow(I_IR, cmap='gray'); axes[1].set_title('Infrared'); axes[1].axis('off')
        axes[2].imshow(overlay); axes[2].set_title(f'Regions: {num_regions}'); axes[2].axis('off')
        plt.tight_layout()
        plt.savefig(vis_out_dir / f'{stem}.png', dpi=80, bbox_inches='tight')
        plt.close()

    print(f"[Done] 可视化已保存到 {vis_out_dir}")
    print(f"  👀 请人工检查:有没有把同一目标切成多块?有没有大面积未分割?")


# ============================================================
# 5. 训练时加载工具(导入用)
# ============================================================

def load_label_map(npz_path: str) -> Tuple[np.ndarray, int]:
    """
    训练时加载预计算结果

    返回:
        label_map: int16 (H, W)
        num_regions: int
    """
    data = np.load(npz_path)
    return data['label_map'], int(data['num_regions'])


def label_map_to_masks(label_map: np.ndarray, num_regions: int) -> List[np.ndarray]:
    """
    若代码需要 List[bool mask] 接口,用此函数转换
    一般直接用 label_map 更高效
    """
    return [(label_map == i) for i in range(1, num_regions + 1)]


# ============================================================
# CLI 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['compute', 'visualize'], default='compute')
    parser.add_argument('--dataset_root', type=str, required=True,
                       help='数据集根目录,需包含 vi/ 和 ir/ 子目录')
    parser.add_argument('--out_dir', type=str, required=True,
                       help='mask 输出目录')
    parser.add_argument('--sam2_ckpt', type=str, default='./sam2_hiera_large.pt')
    parser.add_argument('--vis_subdir', type=str, default='vi')
    parser.add_argument('--ir_subdir', type=str, default='ir')
    parser.add_argument('--max_regions', type=int, default=10,
                       help='每张图最多保留的区域数(K=3路由场景下建议10)')
    parser.add_argument('--min_area', type=int, default=400)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--vis_dir', type=str, default='./mask_vis',
                       help='可视化输出目录(仅 mode=visualize 时用)')
    parser.add_argument('--n_samples', type=int, default=20)
    args = parser.parse_args()

    if args.mode == 'compute':
        precompute_dataset(
            dataset_root=args.dataset_root,
            out_dir=args.out_dir,
            sam2_ckpt=args.sam2_ckpt,
            vis_subdir=args.vis_subdir,
            ir_subdir=args.ir_subdir,
            max_regions=args.max_regions,
            min_area=args.min_area,
            device=args.device,
        )
    elif args.mode == 'visualize':
        visualize_samples(
            dataset_root=args.dataset_root,
            mask_dir=args.out_dir,
            vis_dir=args.vis_dir,
            n_samples=args.n_samples,
            vis_subdir=args.vis_subdir,
            ir_subdir=args.ir_subdir,
        )


if __name__ == '__main__':
    main()
