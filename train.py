"""Train the RCMoEFuse adaptive-k research implementation."""

from net import (
    Restormer_Encoder, Restormer_Decoder,
    DetailFeatureExtraction,
    RegionAwareFuseLayerV2,
)
from utils.dataset import H5Dataset
from utils.loss import Fusionloss, cc, RegionConsistencyLoss, BrightnessProtectionLoss
from region_module.router import get_tau, RoutingBalanceLoss
from region_module.router import RoutingSupervisionLossMultilabel   # 方案A 自适应

import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import sys, time, datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import argparse

parser = argparse.ArgumentParser(description="Train the RCMoEFuse adaptive-k model.")
parser.add_argument("--warm-start", help="Optional compatible initialization checkpoint")
parser.add_argument("--h5", default="data/MSRS_train_imgsize_128_stride_200.h5")
parser.add_argument("--epochs", type=int, default=80)
parser.add_argument("--batch-size", type=int, default=8)
args = parser.parse_args()
if args.epochs < 1 or args.batch_size < 1:
    parser.error("--epochs and --batch-size must be positive.")

PAPER1_CKPT = args.warm_start
device = 'cuda' if torch.cuda.is_available() else 'cpu'

criteria_fusion  = Fusionloss().to(device)
criteria_region  = RegionConsistencyLoss()
criteria_bright  = BrightnessProtectionLoss()
criteria_balance = RoutingBalanceLoss(threshold=0.15)
criteria_routesup = RoutingSupervisionLossMultilabel('adaptive_percentiles.json')  # 方案A

model_str = 'RegionCDDFuse_K5_adaptivek_v2'

num_epochs = args.epochs
lr = 5e-5
batch_size = args.batch_size

coeff_decomp   = 2.
coeff_region   = 0.4
coeff_bright   = 0.5
coeff_balance  = 0.5
coeff_routesup = 1.0

tau_init = 2.0
tau_min  = 0.3
clip_grad_norm_value = 0.01
optim_step  = 20
optim_gamma = 0.5

DIDF_Encoder = nn.DataParallel(Restormer_Encoder()).to(device)
DIDF_Decoder = nn.DataParallel(Restormer_Decoder()).to(device)
DetailFuseLayer = nn.DataParallel(DetailFeatureExtraction(num_layers=1)).to(device)
BaseFuseLayer = nn.DataParallel(
    RegionAwareFuseLayerV2(dim=64, expert_beta=0.5, tau_init=tau_init,
                           router_hidden_dim=32, router_dropout=0.1)).to(device)
BaseFuseLayer.module.multilabel = True  # 方案A: 多标签软承载
BaseFuseLayer.module.adaptive_k = True
BaseFuseLayer.module.energy_thresh = 0.80
BaseFuseLayer.module.k_min = 1
BaseFuseLayer.module.k_max = 3

print(f"[Info] 论文二 v2.2 (自适应分位数强监督路由)")
print(f"[Info] coeff_routesup={coeff_routesup}, coeff_balance={coeff_balance}")

if PAPER1_CKPT:
    print(f"[Init] 加载论文一 ckpt: {PAPER1_CKPT}")
    paper1_ckpt = torch.load(PAPER1_CKPT, map_location=device)
    DIDF_Encoder.load_state_dict(paper1_ckpt['DIDF_Encoder'])
    DIDF_Decoder.load_state_dict(paper1_ckpt['DIDF_Decoder'])
    DetailFuseLayer.load_state_dict(paper1_ckpt['DetailFuseLayer'])
    try:
        paper1_state = paper1_ckpt['BaseFuseLayer']
        current_state = BaseFuseLayer.state_dict()
        loaded = 0
        for key in paper1_state:
            if key in current_state and paper1_state[key].shape == current_state[key].shape:
                current_state[key] = paper1_state[key]; loaded += 1
        BaseFuseLayer.load_state_dict(current_state)
        print(f"[Init] 从论文一加载 {loaded} 个匹配权重")
    except Exception as e:
        print(f"[Warn] BaseFuseLayer 部分加载失败: {e}")
else:
    print("[Init] Training from random initialization.")

optimizer1 = torch.optim.Adam(DIDF_Encoder.parameters(),    lr=lr * 0.1)
optimizer2 = torch.optim.Adam(DIDF_Decoder.parameters(),    lr=lr * 0.1)
optimizer3 = torch.optim.Adam(BaseFuseLayer.parameters(),   lr=lr)
optimizer4 = torch.optim.Adam(DetailFuseLayer.parameters(), lr=lr * 0.1)
scheduler1 = torch.optim.lr_scheduler.StepLR(optimizer1, step_size=optim_step, gamma=optim_gamma)
scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=optim_step, gamma=optim_gamma)
scheduler3 = torch.optim.lr_scheduler.StepLR(optimizer3, step_size=optim_step, gamma=optim_gamma)
scheduler4 = torch.optim.lr_scheduler.StepLR(optimizer4, step_size=optim_step, gamma=optim_gamma)

train_dataset = H5Dataset(args.h5, force_disable_mask=False)
trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
if not train_dataset.has_label:
    raise RuntimeError("论文二要求 H5 包含 label_patchs。")

timestamp = datetime.datetime.now().strftime("%m-%d-%H-%M")
torch.backends.cudnn.benchmark = True
prev_time = time.time()
route_dist_log = []

for epoch in range(num_epochs):
    if epoch < 5:
        for p in DIDF_Encoder.parameters():    p.requires_grad = False
        for p in DIDF_Decoder.parameters():    p.requires_grad = False
        for p in DetailFuseLayer.parameters(): p.requires_grad = False
        for name, p in BaseFuseLayer.named_parameters():
            p.requires_grad = not ('experts.0' in name or 'experts.1' in name or 'experts.2' in name)
        if epoch == 0:
            print(f"\n[Warmup] epoch 0: 只训路由器+新专家")
    elif epoch == 5:
        for p in DIDF_Encoder.parameters():    p.requires_grad = True
        for p in DIDF_Decoder.parameters():    p.requires_grad = True
        for p in DetailFuseLayer.parameters(): p.requires_grad = True
        for p in BaseFuseLayer.parameters():   p.requires_grad = True
        print(f"\n[Warmup End] epoch 5: 解冻所有")

    current_tau = get_tau(epoch, num_epochs, tau_init=tau_init, tau_min=tau_min)
    BaseFuseLayer.module.set_tau(current_tau)

    for i, batch_data in enumerate(trainloader):
        data_VIS, data_IR, label_map, num_regions = batch_data
        data_VIS = data_VIS.to(device); data_IR = data_IR.to(device); label_map = label_map.to(device)

        DIDF_Encoder.train(); DIDF_Decoder.train()
        BaseFuseLayer.train(); DetailFuseLayer.train()
        optimizer1.zero_grad(); optimizer2.zero_grad()
        optimizer3.zero_grad(); optimizer4.zero_grad()

        feature_V_B, feature_V_D, _ = DIDF_Encoder(data_VIS)
        feature_I_B, feature_I_D, _ = DIDF_Encoder(data_IR)
        feature_F_B, aux_info = BaseFuseLayer(
            feature_V_B, feature_I_B, label_map=label_map,
            data_VIS=data_VIS, data_IR=data_IR)
        feature_F_D = DetailFuseLayer(feature_I_D + feature_V_D)
        data_Fuse, _ = DIDF_Decoder(data_VIS, feature_F_B, feature_F_D)

        cc_loss_B = cc(feature_V_B, feature_I_B)
        cc_loss_D = cc(feature_V_D, feature_I_D)
        loss_decomp = (cc_loss_D) ** 2 / (1.01 + cc_loss_B)
        fusionloss, _, _ = criteria_fusion(data_VIS, data_IR, data_Fuse)

        if 'signatures' in aux_info:
            loss_region = criteria_region(data_Fuse, data_VIS, data_IR, label_map,
                                          aux_info['signatures'], aux_info['valid_mask'])
        else:
            loss_region = torch.tensor(0.0, device=data_Fuse.device)
        loss_bright = criteria_bright(data_Fuse, data_VIS, data_IR)

        if 'soft_weights' in aux_info and i == 0:
            sw = aux_info['soft_weights']; vm = aux_info['valid_mask']
            mask = vm.unsqueeze(-1).float()
            avg_w = (sw * mask).sum(dim=(0, 1)) / (mask.sum() + 1e-6)
            print(f"\n[Debug] avg_weights: {[round(x,3) for x in avg_w.tolist()]}")
            pl = criteria_routesup.get_label_distribution(aux_info['signatures'], aux_info['valid_mask'])
            print(f"[Debug] pseudo_label_dist: {[round(x,3) for x in pl.tolist()]}")

        if 'soft_weights' in aux_info:
            loss_balance = criteria_balance(aux_info['soft_weights'], aux_info['valid_mask'])
        else:
            loss_balance = torch.tensor(0.0, device=data_Fuse.device)

        if 'logits' in aux_info and 'signatures' in aux_info:
            loss_routesup = criteria_routesup(aux_info['logits'], aux_info['signatures'], aux_info['valid_mask'])
        else:
            loss_routesup = torch.tensor(0.0, device=data_Fuse.device)

        loss = (fusionloss + coeff_decomp * loss_decomp + coeff_region * loss_region +
                coeff_bright * loss_bright + coeff_balance * loss_balance +
                coeff_routesup * loss_routesup)
        loss.backward()

        for params in [DIDF_Encoder.parameters(), DIDF_Decoder.parameters(),
                       BaseFuseLayer.parameters(), DetailFuseLayer.parameters()]:
            nn.utils.clip_grad_norm_(params, max_norm=clip_grad_norm_value, norm_type=2)
        optimizer1.step(); optimizer2.step(); optimizer3.step(); optimizer4.step()

        batches_done = epoch * len(trainloader) + i
        batches_left = num_epochs * len(trainloader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()
        sys.stdout.write(
            "\r[Ep %d/%d] [B %d/%d] [tau=%.3f] [loss: %.4f] [Lbri %.4f] [Lbal %.4f] [Lsup %.4f] ETA: %.10s"
            % (epoch, num_epochs, i, len(trainloader), current_tau, loss.item(),
               loss_bright.item(), loss_balance.item(), loss_routesup.item(), time_left))

    scheduler1.step(); scheduler2.step(); scheduler3.step(); scheduler4.step()
    for opt in [optimizer1, optimizer2, optimizer3, optimizer4]:
        if opt.param_groups[0]['lr'] <= 1e-6:
            opt.param_groups[0]['lr'] = 1e-6

    if (epoch + 1) % 5 == 0:
        BaseFuseLayer.eval()
        with torch.no_grad():
            sV, sI, sL, _ = next(iter(trainloader))
            sV = sV.to(device); sI = sI.to(device); sL = sL.to(device)
            fV, _, _ = DIDF_Encoder(sV); fI, _, _ = DIDF_Encoder(sI)
            _, aux = BaseFuseLayer(fV, fI, label_map=sL, data_VIS=sV, data_IR=sI)
            if 'soft_weights' in aux:
                router_inner = BaseFuseLayer.module.router
                dist, counts = router_inner.get_class_distribution(aux['signatures'], aux['valid_mask'])
                cn = ['similar', 'ir_dom', 'vis_dom', 'dark_vis', 'complex']
                print(f"\n[Routing] epoch {epoch+1} tau={current_tau:.3f}:")
                for n, p, c in zip(cn, dist, counts):
                    print(f"  {n:>10}: {p.item()*100:5.1f}%%  ({c.item()})")
                route_dist_log.append((epoch+1, current_tau, dist.cpu().tolist()))

    if (epoch + 1) % 10 == 0:
        os.makedirs('models', exist_ok=True)
        torch.save({
            'DIDF_Encoder': DIDF_Encoder.state_dict(),
            'DIDF_Decoder': DIDF_Decoder.state_dict(),
            'BaseFuseLayer': BaseFuseLayer.state_dict(),
            'DetailFuseLayer': DetailFuseLayer.state_dict(),
            'epoch': epoch, 'tau': current_tau, 'use_paper2': True,
        }, f'models/ckpt_K5_adaptivek_v2_epoch{epoch+1}.pth')
        print(f'\n[AutoSave] epoch {epoch+1} 已保存')

os.makedirs('models', exist_ok=True)
save_path = os.path.join("models", model_str + "_" + timestamp + '.pth')
torch.save({
    'DIDF_Encoder': DIDF_Encoder.state_dict(),
    'DIDF_Decoder': DIDF_Decoder.state_dict(),
    'BaseFuseLayer': BaseFuseLayer.state_dict(),
    'DetailFuseLayer': DetailFuseLayer.state_dict(),
    'tau_final': current_tau, 'route_dist_log': route_dist_log, 'use_paper2': True,
}, save_path)
print(f"\n\n[Done] 自适应分位数 checkpoint 已保存: {save_path}")
