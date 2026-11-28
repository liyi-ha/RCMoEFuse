"""Prepare registered infrared, visible and region-label patches for training."""

import os
import h5py
import numpy as np
from tqdm import tqdm
from skimage.io import imread

data_name = "MSRS_train"
img_size = 128
stride = 200
IR_dir = "MSRS_train/ir"
VIS_dir = "MSRS_train/vi"
MASK_DIR = "MSRS_masks_train"
OUT_DIR = "data"


# ============= 工具函数 =============

def get_img_file(file_name):
    imagelist = []
    for parent, dirnames, filenames in os.walk(file_name):
        for filename in filenames:
            if filename.lower().endswith(('.bmp', '.dib', '.png', '.jpg', '.jpeg',
                                          '.pbm', '.pgm', '.ppm', '.tif', '.tiff', '.npy')):
                imagelist.append(os.path.join(parent, filename))
        return imagelist


def rgb2y(img):
    y = img[0:1, :, :] * 0.299000 + img[1:2, :, :] * 0.587000 + img[2:3, :, :] * 0.114000
    return y


def Im2Patch(img, win, stride=1):
    channels, height, width = img.shape
    patches = [img[:, row:row + win, col:col + win]
               for row in range(0, height - win + 1, stride)
               for col in range(0, width - win + 1, stride)]
    if not patches:
        return np.empty((channels, win, win, 0), dtype=img.dtype)
    return np.stack(patches, axis=-1)


def is_low_contrast(image):
    low, high = np.percentile(image, (10, 90))
    return (high - low) / max(high, 1e-6) < 0.1


def load_label_map(mask_dir, image_stem, img_shape):
    """
    加载对应图像的 label_map。

    Args:
        mask_dir:    预计算 mask 目录
        image_stem:  图像文件名(不带后缀)
        img_shape:   (H, W),用于校验维度

    Returns:
        label_map: (H, W) int16,或 None(若文件不存在)
    """
    if mask_dir is None:
        return None
    npz_path = os.path.join(mask_dir, image_stem + '.npz')
    if not os.path.exists(npz_path):
        return None

    data = np.load(npz_path)
    label_map = data['label_map'].astype(np.int16)

    # 校验:label_map 与原图必须同尺寸
    if label_map.shape != img_shape:
        # SAM2 时输入原图,理论上 shape 应一致;如不一致则报警
        import cv2
        label_map = cv2.resize(
            label_map, (img_shape[1], img_shape[0]),
            interpolation=cv2.INTER_NEAREST
        ).astype(np.int16)

    return label_map


# ============= 主流程 =============

IR_files = sorted(get_img_file(IR_dir))
VIS_files = sorted(get_img_file(VIS_dir))

if not IR_files or not VIS_files:
    raise FileNotFoundError(f"Place aligned image pairs in {IR_dir} and {VIS_dir}")
if [os.path.basename(p) for p in IR_files] != [os.path.basename(p) for p in VIS_files]:
    raise ValueError("Infrared and visible filenames must match.")
if not os.path.isdir(MASK_DIR):
    raise FileNotFoundError(f"Place the region label maps in {MASK_DIR}")
use_mask = True

os.makedirs(OUT_DIR, exist_ok=True)
out_h5 = os.path.join(
    OUT_DIR,
    data_name + '_imgsize_' + str(img_size) + "_stride_" + str(stride) + '.h5'
)
h5f = h5py.File(out_h5, 'w')
h5_ir = h5f.create_group('ir_patchs')
h5_vis = h5f.create_group('vis_patchs')
h5_label = h5f.create_group('label_patchs') if use_mask else None

train_num = 0
skipped_no_mask = 0

for i in tqdm(range(len(IR_files)), desc='processing'):
    # ===== 读图(自动适配 RGB / 灰度,兼容 IVF 和 MIF)=====
    vis_raw = imread(VIS_files[i]).astype(np.float32) / 255.
    if vis_raw.ndim == 3:
        # RGB 图(IVF 的可见光):(H, W, 3) → (3, H, W) → 灰度 (1, H, W)
        I_VIS = rgb2y(vis_raw.transpose(2, 0, 1))
    else:
        # 已经是灰度图(MIF 的 MRI):(H, W) → (1, H, W)
        I_VIS = vis_raw[None, :, :]

    ir_raw = imread(IR_files[i]).astype(np.float32) / 255.
    if ir_raw.ndim == 3:
        # 万一 IR 也是 RGB(罕见,某些 PET/SPECT 可能是伪彩色)
        I_IR = rgb2y(ir_raw.transpose(2, 0, 1))
    else:
        I_IR = ir_raw[None, :, :]

    H_img, W_img = I_IR.shape[1], I_IR.shape[2]
    # ===== 读 label_map =====
    label_map_full = None
    if use_mask:
        image_stem = os.path.splitext(os.path.basename(IR_files[i]))[0]
        label_map_full = load_label_map(MASK_DIR, image_stem, (H_img, W_img))
        if label_map_full is None:
            skipped_no_mask += 1
            continue  # 跳过没有 mask 的图(确保所有 patch 都有 label_map)

    # ===== 切 patch =====
    I_IR_Patch_Group = Im2Patch(I_IR, img_size, stride)  # (1, win, win, N)
    I_VIS_Patch_Group = Im2Patch(I_VIS, img_size, stride)  # (1, win, win, N)

    if use_mask:
        # label_map 也按完全相同的方式切(注意要 (1, H, W) 形状)
        label_map_3d = label_map_full[None, :, :].astype(np.float32)  # (1, H, W)
        Label_Patch_Group = Im2Patch(label_map_3d, img_size, stride)  # (1, win, win, N)

    # ===== 逐 patch 筛选 + 写入 =====
    n_patches = I_IR_Patch_Group.shape[-1]
    for ii in range(n_patches):
        bad_IR = is_low_contrast(I_IR_Patch_Group[0, :, :, ii])
        bad_VIS = is_low_contrast(I_VIS_Patch_Group[0, :, :, ii])
        if bad_IR or bad_VIS:
            continue

        avl_IR = I_IR_Patch_Group[0, :, :, ii][None, ...]  # (1, win, win)
        avl_VIS = I_VIS_Patch_Group[0, :, :, ii][None, ...]

        h5_ir.create_dataset(str(train_num),
                             data=avl_IR, dtype=avl_IR.dtype, shape=avl_IR.shape)
        h5_vis.create_dataset(str(train_num),
                              data=avl_VIS, dtype=avl_VIS.dtype, shape=avl_VIS.shape)

        if use_mask:
            # 保存 label patch(int16 节省空间)
            avl_LBL = Label_Patch_Group[0, :, :, ii].astype(np.int16)  # (win, win)
            h5_label.create_dataset(str(train_num),
                                    data=avl_LBL, dtype=avl_LBL.dtype, shape=avl_LBL.shape)

        train_num += 1

h5f.close()

print(f"\n[Done] 已生成 {out_h5}")
print(f"  总 patch 数: {train_num}")
if use_mask:
    print(f"  含 label_map: ✓")
    print(f"  跳过(无 mask 的图): {skipped_no_mask}")
else:
    print(f"  含 label_map: ✗ (需要时请先跑 precompute_masks.py)")

# ============= 验证 H5 =============
with h5py.File(out_h5, 'r') as f:
    print(f"\n[Verify] H5 结构:")
    for top_key in f.keys():
        sub = f[top_key]
        n = len(sub.keys())
        print(f"  /{top_key}/: {n} entries")
        # 打印第一个 entry 的 shape
        if not n:
            raise ValueError("No patches were produced. Check image sizes, contrast and masks.")
        first_key = list(sub.keys())[0]
        print(f"    sample [{first_key}] shape={sub[first_key].shape}, dtype={sub[first_key].dtype}")