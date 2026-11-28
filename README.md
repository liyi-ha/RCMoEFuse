# RCMoEFuse

**Region-guided multi-label mixture of experts for infrared and visible image fusion**

RCMoEFuse uses the same spatial partition for a registered infrared and visible image pair. Each region can call on several fusion experts. In a night scene, for example, the infrared image can reveal a pedestrian while the visible image supplies the outline of a doorway beside them.

**Release status.** Training and inference source code is available here. We will release the pretrained RCMoEFuse weights after the paper is accepted.

## 🔬 How regional fusion works

1. **Describe the region.** Five measurements summarize infrared saliency, visible texture, illumination, cross-modal mutual information and intensity differences.
2. **Select the experts.** A small network maps those measurements to five independent scores. The experts specialize in shared structure, infrared cues, visible texture, low-light enhancement and complex cross-modal interaction.
3. **Reconstruct the image.** The shared partition maps expert weights back to pixels. A decoder combines the resulting base features with the fused detail features. For color inputs, the original visible chroma is recombined with the reconstructed luminance.

![Visible images, infrared images and shared region partitions for two street scenes](assets/region-partitions.jpg)

*The columns show the visible image (VIS), infrared image (IR) and region labels (L). Each color in L identifies a spatial region over which the router summarizes the two inputs.*

### Adaptive expert selection

For each region $r$, the router in the paper assigns expert $k$ an independent score from its logit $z_{r,k}$.

$$
m_{r,k}=\mathrm{sigmoid}\left(\frac{z_{r,k}}{\tau\tau_k}\right), \quad \tau_k=\exp(\xi_k).
$$

Each expert learns its own temperature $\tau_k$, shared across regions. The global temperature $\tau$ is shared by all experts and annealed during training. At inference, the router retains the learned expert temperatures and sets the global temperature to $0.3$.

Within each region, the router ranks the five scores and finds the smallest number of experts whose cumulative score reaches 80% of the total. It clips that count to the range 1–3 and combines the selected experts' outputs using their scores. When the three-expert cap applies, the selected scores can cover less than 80% of the total.

## 🖼️ Qualitative comparisons

**Night street · MSRS 00802N.** The infrared input shows the pedestrian's silhouette. The visible input reveals the traffic sign and the lit entrance. The red inset enlarges the entrance so its outline can be compared across fusion methods. RCMoEFuse is labeled **Ours** in each comparison.

![Fusion comparison for a night street with a pedestrian and an illuminated doorway](assets/fusion-night-street.jpg)

<details>
<summary>Daytime truck and rooftop details</summary>

**Truck · MSRS 01527D.** The enlarged area shows the horizontal step and supports in shadow beneath the bright truck body.

![Fusion comparison of a delivery truck with the area below the body enlarged](assets/fusion-truck.jpg)

**Rooftop · TNO 18.** The inset shows the roof texture and skylight beside the high-contrast roof edge. The comparison uses imagery from TNO, Soesterberg, The Netherlands. [TNO Image Fusion Dataset, Alexander Toet](https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/1008029) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

![Fusion comparison of a house, highlighting the skylight and roof texture](assets/fusion-rooftop.jpg)

</details>

## 🎯 Downstream object detection

**Night crossing · MSRS.** The panels show predictions from a COCO-pretrained YOLOv8s detector applied to the source and fused images. The blue and magenta rectangles mark the enlarged crops. The boxes labeled “person” show the detector's predicted locations and confidence scores.

![Pedestrian detection across infrared, visible and fused images at a night crossing](assets/detection-road-crossing.jpg)

<details>
<summary>Pedestrian and bicycle scene</summary>

The RCMoEFuse panel contains a pedestrian detection scored 0.89 and a bicycle detection scored 0.30. The two crops locate those predictions within the street scene.

![Night street detection comparison with a pedestrian and a bicycle highlighted](assets/detection-pedestrian-bicycle.jpg)

</details>

## 📂 Datasets

| Dataset | Use in this project | Source |
| --- | --- | --- |
| MSRS | Training, fusion evaluation and downstream detection | [MSRS dataset and splits](https://github.com/Linfeng-Tang/MSRS) |
| RoadScene | Fusion evaluation | [RoadScene aligned image pairs](https://github.com/hanna-xu/RoadScene) |
| TNO | Fusion evaluation | [TNO Image Fusion Dataset](https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/1008029) |

## ⚙️ Training and inference

### Install the dependencies

Run these Bash commands from the RCMoEFuse repository root in a Python 3.10+ environment. The training script uses CUDA when available and otherwise selects the CPU. The four source files below provide the encoder, decoder, fusion loss and evaluation utilities from Zhao et al.'s [CDDFuse implementation](https://github.com/Zhaozixiang1228/MMIF-CDDFuse/tree/73681d28f6100461f1b214ecf77a93b495be227b).

```bash
mkdir -p cddfuse/utils
cddfuse_src=https://raw.githubusercontent.com/Zhaozixiang1228/MMIF-CDDFuse/73681d28f6100461f1b214ecf77a93b495be227b
for file in net.py utils/Evaluator.py utils/img_read_save.py utils/loss.py; do
  curl --fail --location "$cddfuse_src/$file" --output "cddfuse/$file" || exit 1
done
python -m pip install -r requirements.txt
```

### Prepare the image pairs

Place the registered infrared and visible images in `ir/` and `vi/`, respectively, with matching filenames. The following example uses the MSRS training and test splits.

```text
MSRS_train/
  ir/                 # infrared images
  vi/                 # registered visible images
MSRS_masks_train/     # generated training region maps
test_img/MSRS/
  ir/
  vi/
  masks/              # generated test region maps
```

To generate the regions, install SAM 2 and download the original SAM 2 Hiera Large checkpoint (`sam2_hiera_large.pt`). The commands below assume that checkpoint is in the repository root. If you already have aligned region maps, place one `.npz` per image in the corresponding masks directory, using the image stem and a two-dimensional integer `label_map` array. [SAM 2 installation and checkpoints](https://github.com/facebookresearch/sam2)

```bash
python precompute_masks.py --dataset_root MSRS_train --out_dir MSRS_masks_train --sam2_ckpt sam2_hiera_large.pt
python precompute_masks.py --dataset_root test_img/MSRS --out_dir test_img/MSRS/masks --sam2_ckpt sam2_hiera_large.pt
python dataprocessing.py
```

### Train

The preprocessing step writes aligned 128 × 128 image and mask patches to `data/MSRS_train_imgsize_128_stride_200.h5`. The default training run uses 80 epochs, a batch size of 8 and random initialization. To initialize from an existing compatible checkpoint, add `--warm-start path/to/checkpoint.pth`.

```bash
python train.py
```

### Fuse a test set

Replace `path/to/checkpoint.pth` with a checkpoint produced by training in `models/`.

```bash
python infer.py --checkpoint path/to/checkpoint.pth --dataset MSRS
```

Fused images are written to `test_result/MSRS_region_p2/` and luminance images to `test_result/MSRS_region_p2_gray/`. To evaluate all three benchmarks, prepare matching `ir/`, `vi/` and `masks/` folders under each dataset in `test_img/`, then pass `--dataset TNO RoadScene MSRS`.
