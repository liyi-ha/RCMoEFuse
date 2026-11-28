"""Run RCMoEFuse inference and evaluate fused luminance."""

from net import (
    Restormer_Encoder, Restormer_Decoder,
    DetailFeatureExtraction,
    RegionAwareFuseLayerV2,
    highlight_protection,
)
import os
import cv2
import numpy as np
from cddfuse.utils.Evaluator import Evaluator
import torch
import torch.nn as nn
from cddfuse.utils.img_read_save import image_read_cv2
from skimage.metrics import structural_similarity
import argparse


# ============= 配置 =============
parser = argparse.ArgumentParser(description="Fuse registered infrared and visible images.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--dataset", nargs="+", default=["TNO", "RoadScene", "MSRS"])
parser.add_argument("--test-root", default="test_img")
parser.add_argument("--out-dir", default="test_result")
args = parser.parse_args()

ckpt_path = args.checkpoint
inference_tau = 0.3
model_name = "RCMoEFuse"


# ============= 辅助函数 =============

def is_truly_color(img_bgr):
    """判断一张图是真彩色还是伪3通道灰度。"""
    if img_bgr is None or img_bgr.ndim < 3:
        return False
    if img_bgr.shape[2] == 1:
        return False
    b, g, r = img_bgr[:, :, 0], img_bgr[:, :, 1], img_bgr[:, :, 2]
    # 三通道完全一样 = 伪3通道灰度
    if np.array_equal(b, g) and np.array_equal(g, r):
        return False
    return True


# ============= 主循环 =============

for dataset_name in args.dataset:
    print("\n" * 2 + "=" * 80)
    print("The test result of " + dataset_name + ' (Paper 2: K=5 Learnable Routing):')

    test_folder      = os.path.join(args.test_root, dataset_name)
    test_out_folder  = os.path.join(args.out_dir, dataset_name + '_region_p2')
    test_out_gray    = os.path.join(args.out_dir, dataset_name + '_region_p2_gray')
    test_mask_folder = os.path.join(args.test_root, dataset_name, 'masks')

    os.makedirs(test_out_folder, exist_ok=True)
    os.makedirs(test_out_gray, exist_ok=True)

    # ============= 创建模型 =============
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Encoder = nn.DataParallel(Restormer_Encoder()).to(device)
    Decoder = nn.DataParallel(Restormer_Decoder()).to(device)
    DetailFuseLayer = nn.DataParallel(DetailFeatureExtraction(num_layers=1)).to(device)

    BaseFuseLayer = nn.DataParallel(
        RegionAwareFuseLayerV2(
            dim=64,
            expert_beta=0.5,
            tau_init=inference_tau,
            router_hidden_dim=32,
            router_dropout=0.1,
        )
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    Encoder.load_state_dict(ckpt['DIDF_Encoder'])
    Decoder.load_state_dict(ckpt['DIDF_Decoder'])
    BaseFuseLayer.load_state_dict(ckpt['BaseFuseLayer'])
    DetailFuseLayer.load_state_dict(ckpt['DetailFuseLayer'])

    Encoder.eval()
    Decoder.eval()
    BaseFuseLayer.eval()
    BaseFuseLayer.module.multilabel = True
    BaseFuseLayer.module.adaptive_k = True
    BaseFuseLayer.module.energy_thresh = 0.80
    BaseFuseLayer.module.k_min = 1
    BaseFuseLayer.module.k_max = 3
    DetailFuseLayer.eval()

    BaseFuseLayer.module.set_tau(inference_tau)

    # 统计该数据集有多少彩色/灰度图
    n_color, n_gray = 0, 0

    # ============= 推理 =============
    with torch.no_grad():
        for img_name in os.listdir(os.path.join(test_folder, "ir")):

            # IR 始终用灰度
            data_IR_np = image_read_cv2(os.path.join(test_folder, "ir", img_name), mode='GRAY')
            data_IR = data_IR_np[np.newaxis, np.newaxis, ...] / 255.0

            # VIS 读 BGR 保留色彩
            vis_path = os.path.join(test_folder, "vi", img_name)
            vis_bgr = cv2.imread(vis_path, cv2.IMREAD_COLOR)

            if is_truly_color(vis_bgr):
                # 真彩色:转 YCrCb,只用 Y 通道送网络
                vis_ycrcb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2YCrCb)
                vis_y  = vis_ycrcb[:, :, 0]
                vis_cr = vis_ycrcb[:, :, 1]
                vis_cb = vis_ycrcb[:, :, 2]
                is_color = True
                n_color += 1
            else:
                # 灰度图(包括伪3通道):直接用
                vis_y = image_read_cv2(vis_path, mode='GRAY')
                vis_cr = None
                vis_cb = None
                is_color = False
                n_gray += 1

            data_VIS = vis_y[np.newaxis, np.newaxis, ...] / 255.0

            data_IR  = torch.FloatTensor(data_IR).to(device)
            data_VIS = torch.FloatTensor(data_VIS).to(device)

            # 加载该图的 SAM2 mask
            label_map = None
            mask_npz = os.path.join(test_mask_folder, os.path.splitext(img_name)[0] + '.npz')
            if os.path.exists(mask_npz):
                data = np.load(mask_npz)
                label_map_np = data['label_map'].astype(np.int32)
                label_map = torch.from_numpy(label_map_np).long().unsqueeze(0).to(device)
            else:
                raise FileNotFoundError(f"Missing region labels for {img_name}: {mask_npz}")

            # 编码
            feature_V_B, feature_V_D, _ = Encoder(data_VIS)
            feature_I_B, feature_I_D, _ = Encoder(data_IR)

            # 融合(论文二:K=5 软装配)
            feature_F_B, _ = BaseFuseLayer(
                feature_V_B, feature_I_B,
                label_map=label_map,
                data_VIS=data_VIS, data_IR=data_IR,
            )
            feature_F_D = DetailFuseLayer(feature_V_D + feature_I_D)

            data_Fuse, _ = Decoder(data_VIS, feature_F_B, feature_F_D)

            # ===== 关键顺序:先归一化到 [0,1],再做高光保护 =====
            # 若顺序反了(先cap后归一化),归一化会把路灯重新拉回最亮,cap就被撤销了
            data_Fuse = (data_Fuse - torch.min(data_Fuse)) / (torch.max(data_Fuse) - torch.min(data_Fuse)).clamp_min(1e-12)
            # 高光保护:此时 data_Fuse / data_IR / data_VIS 都在 [0,1],阈值 0.9 才有意义
            data_Fuse = highlight_protection(data_Fuse, data_IR, data_VIS, threshold=0.9)

            # 融合后的 Y 通道(0-255 uint8)
            fi_y = np.squeeze((data_Fuse * 255).cpu().numpy()).astype(np.uint8)

            # 保存灰度副本(用于指标计算,确保与 baseline 公平对比)
            gray_save_path = os.path.join(test_out_gray, os.path.splitext(img_name)[0] + '.png')
            cv2.imwrite(gray_save_path, fi_y)

            # 保存主输出
            save_path = os.path.join(test_out_folder, os.path.splitext(img_name)[0] + '.png')
            if is_color and vis_cr is not None:
                # 真彩色:合并 Y' + 原 Cr + 原 Cb -> BGR
                fi_ycrcb = np.stack([fi_y, vis_cr, vis_cb], axis=2)
                fi_bgr = cv2.cvtColor(fi_ycrcb, cv2.COLOR_YCrCb2BGR)
                cv2.imwrite(save_path, fi_bgr)
            else:
                # 灰度图:直接保存
                cv2.imwrite(save_path, fi_y)

    # 打印数据集类型统计
    print(f"  [Info] 彩色图: {n_color}, 灰度图: {n_gray}")

    # ============= 评估指标(用灰度副本,公平对比)=============
    ori_img_folder = test_folder

    metric_result = np.zeros((8))
    n_images = 0
    for img_name in os.listdir(os.path.join(ori_img_folder, "ir")):
        ir = image_read_cv2(os.path.join(ori_img_folder, "ir", img_name), 'GRAY')
        vi = image_read_cv2(os.path.join(ori_img_folder, "vi", img_name), 'GRAY')
        fi_path = os.path.join(test_out_gray, os.path.splitext(img_name)[0] + ".png")
        if not os.path.exists(fi_path):
            continue
        fi = image_read_cv2(fi_path, 'GRAY')
        metric_result += np.array([
            Evaluator.EN(fi), Evaluator.SD(fi),
            Evaluator.SF(fi), Evaluator.MI(fi, ir, vi),
            Evaluator.SCD(fi, ir, vi), Evaluator.VIFF(fi, ir, vi),
            Evaluator.Qabf(fi, ir, vi),
            structural_similarity(fi, ir, data_range=255) + structural_similarity(fi, vi, data_range=255),
        ])
        n_images += 1

    metric_result /= n_images

    print("\t\t EN\t SD\t SF\t MI\tSCD\tVIF\tQabf\tSSIM")
    print(model_name + '\t'
          + str(np.round(metric_result[0], 2)) + '\t'
          + str(np.round(metric_result[1], 2)) + '\t'
          + str(np.round(metric_result[2], 2)) + '\t'
          + str(np.round(metric_result[3], 2)) + '\t'
          + str(np.round(metric_result[4], 2)) + '\t'
          + str(np.round(metric_result[5], 2)) + '\t'
          + str(np.round(metric_result[6], 2)) + '\t'
          + str(np.round(metric_result[7], 2))
          )
    print("=" * 80)
