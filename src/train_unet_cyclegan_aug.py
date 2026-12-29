"""
train_unet_cyclegan_aug.py
--------------------------
Controlled A/B comparison on RAW MoNuSeg H&E tiles (exact same 35/7/9 slide split):
    1. baseline_raw       : U-Net trained on raw H&E tiles (spatial aug only)
    2. cyclegan_aug_raw   : U-Net trained on raw H&E tiles + CycleGAN random
                            stain translation (G_AB / G_BA with prob=p_stain)
                            -> ZERO extra latency at inference!

Both models are evaluated identically on the held-out 9-slide RAW test set
(441 tiles) using Dice, IoU, Panoptic Quality (PQ/SQ/DQ), count error, area error,
and latency/tile.
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from models import UNet
from losses import get_loss_fn
from cyclegan import ResNetGenerator
from metrics import dice as dice_metric, iou as iou_metric, panoptic_quality
from instances import binary_to_instances
from hardware import setup_hardware


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RawNucleiDataset(Dataset):
    def __init__(self, image_dir: str, mask_dir: str, augment: bool = False, max_tiles: int = 0):
        self.image_paths = sorted(Path(image_dir).glob("*.png"))
        if max_tiles > 0 and len(self.image_paths) > max_tiles:
            rng = random.Random(42)
            self.image_paths = sorted(rng.sample(self.image_paths, max_tiles))
        self.mask_dir = Path(mask_dir)
        self.augment = augment
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        p = self.image_paths[idx]
        img = Image.open(p).convert("RGB")
        msk = Image.open(self.mask_dir / p.name).convert("L")
        if self.augment:
            if random.random() > 0.5:
                img, msk = TF.hflip(img), TF.hflip(msk)
            if random.random() > 0.5:
                img, msk = TF.vflip(img), TF.vflip(msk)
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                img, msk = TF.rotate(img, angle), TF.rotate(msk, angle)
        img_t = self.to_tensor(img)
        msk_t = (self.to_tensor(msk) > 0.5).float()
        return img_t, msk_t


def load_cyclegan_generators(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    ngf = cfg.get("ngf", 24)
    n_blocks = cfg.get("n_residual_blocks", 4)
    G_AB = ResNetGenerator(ngf=ngf, n_residual_blocks=n_blocks).to(device).eval()
    G_BA = ResNetGenerator(ngf=ngf, n_residual_blocks=n_blocks).to(device).eval()
    G_AB.load_state_dict(ckpt["G_AB"])
    G_BA.load_state_dict(ckpt["G_BA"])
    return G_AB, G_BA


@torch.no_grad()
def apply_cyclegan_stain_aug(images: torch.Tensor, G_AB, G_BA, p_stain: float = 0.5) -> torch.Tensor:
    """Randomly translate images in a batch via G_AB or G_BA on GPU."""
    out = images.clone()
    B = images.shape[0]
    for i in range(B):
        if random.random() < p_stain:
            gen = G_AB if random.random() < 0.5 else G_BA
            x = images[i:i+1] * 2.0 - 1.0
            y = (gen(x) + 1.0) * 0.5
            out[i] = y[0].clamp(0.0, 1.0)
    return out


def train_variant(
    name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn,
    device: torch.device,
    epochs: int = 12,
    lr: float = 3e-4,
    seed: int = 42,
    base_ch: int = 32,
    G_AB=None,
    G_BA=None,
    p_stain: float = 0.5,
    ckpt_path: Path = None,
):
    set_seed(seed)
    model = UNet(base_ch=base_ch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_dice = -1.0
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            if G_AB is not None and G_BA is not None and p_stain > 0:
                imgs = apply_cyclegan_stain_aug(imgs, G_AB, G_BA, p_stain=p_stain)
            opt.zero_grad()
            logits = model(imgs)
            loss = loss_fn(logits, masks)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item())
        sched.step()

        # Validation
        model.eval()
        vd = []
        with torch.no_grad():
            for imgs, masks in val_loader:
                probs = torch.sigmoid(model(imgs.to(device))).cpu().numpy()
                msks = masks.numpy()
                for pr, gt in zip(probs, msks):
                    vd.append(float(dice_metric((pr[0] >= 0.40).astype(np.uint8), (gt[0] > 0.5).astype(np.uint8))))
        val_dice = float(np.mean(vd))
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": model.state_dict(), "val_dice": best_val_dice, "epoch": ep}, ckpt_path)
        print(f"[{name}] Ep {ep:02d}/{epochs} loss={tr_loss/len(train_loader):.4f} val_dice={val_dice:.4f} (best={best_val_dice:.4f}) [{time.time()-t_start:.0f}s]", flush=True)

    # Load best checkpoint back
    if ckpt_path is not None and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def evaluate_test(model, test_img_dir: Path, test_mask_dir: Path, device: torch.device, threshold: float = 0.40, min_distance: int = 10):
    paths = sorted(test_img_dir.glob("*.png"))
    dices, ious, pqs, sqs, dqs, cerrs, aerrs, lats = [], [], [], [], [], [], [], []
    for p in paths:
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        gt = (np.asarray(Image.open(test_mask_dir / p.name).convert("L")) > 127).astype(np.uint8)
        t0 = time.perf_counter()
        x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
        prob = torch.sigmoid(model(x)).squeeze().cpu().numpy()
        lats.append((time.perf_counter() - t0) * 1000.0)
        pred = (prob >= threshold).astype(np.uint8)
        dices.append(float(dice_metric(pred, gt)))
        ious.append(float(iou_metric(pred, gt)))
        gt_i = binary_to_instances(gt, min_distance=min_distance)
        pr_i = binary_to_instances(pred, min_distance=min_distance)
        pq = panoptic_quality(gt_i, pr_i)
        pqs.append(float(pq["pq"]))
        sqs.append(float(pq["sq"]))
        dqs.append(float(pq["dq"]))
        if gt_i.max() > 0:
            cerrs.append(abs(int(pr_i.max()) - int(gt_i.max())) / int(gt_i.max()))
        if gt.sum() > 0:
            aerrs.append(abs(float(pred.sum()) - float(gt.sum())) / float(gt.sum()))
    avg_lat = float(np.mean(lats))
    return {
        "dice": round(float(np.mean(dices)), 4),
        "iou": round(float(np.mean(ious)), 4),
        "pq": round(float(np.mean(pqs)), 4),
        "sq": round(float(np.mean(sqs)), 4),
        "dq": round(float(np.mean(dqs)), 4),
        "count_error_pct": round(float(np.mean(cerrs)) * 100.0, 2),
        "area_error_pct": round(float(np.mean(aerrs)) * 100.0, 2),
        "latency_ms_per_tile": round(avg_lat, 2),
        "throughput_tiles_s": round(1000.0 / max(avg_lat, 1e-6), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/MoNuSeg/tiles_raw")
    parser.add_argument("--cyclegan-ckpt", type=str, default="results/checkpoints/cyclegan_raw/cyclegan_best.pth")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--max-train-tiles", type=int, default=500)
    parser.add_argument("--p-stain", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", type=str, default="results/tables/ablation_cyclegan_raw_aug.csv")
    args = parser.parse_args()

    hw = setup_hardware(gpu_fraction=0.90)
    device = hw["device"]

    root = Path(args.data_root)
    tr_ds = RawNucleiDataset(root / "train" / "images", root / "train" / "masks", augment=True, max_tiles=args.max_train_tiles)
    va_ds = RawNucleiDataset(root / "val" / "images", root / "val" / "masks", augment=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    loss_fn = get_loss_fn("combined", lambda_bce=0.3)

    # 1. Baseline U-Net on Raw H&E
    print(f"=== Training Baseline U-Net (base_ch={args.base_ch}, {len(tr_ds)} tiles, Raw H&E) ===", flush=True)
    m_base = train_variant(
        "baseline_raw", tr_loader, va_loader, loss_fn, device,
        epochs=args.epochs, seed=args.seed, base_ch=args.base_ch,
        ckpt_path=Path("results/checkpoints/unet_raw_baseline.pth"),
    )
    res_base = evaluate_test(m_base, root / "test" / "images", root / "test" / "masks", device)
    res_base["method"] = "U-Net Raw H&E Baseline"

    # 2. U-Net + CycleGAN Stain Augmentation (zero test-time overhead!)
    print(f"=== Training U-Net + CycleGAN Stain Aug (base_ch={args.base_ch}, p_stain={args.p_stain}) ===", flush=True)
    G_AB, G_BA = load_cyclegan_generators(args.cyclegan_ckpt, device)
    m_cyc = train_variant(
        "cyclegan_aug_raw", tr_loader, va_loader, loss_fn, device,
        epochs=args.epochs, seed=args.seed, base_ch=args.base_ch, G_AB=G_AB, G_BA=G_BA, p_stain=args.p_stain,
        ckpt_path=Path("results/checkpoints/unet_raw_cyclegan_aug.pth"),
    )
    res_cyc = evaluate_test(m_cyc, root / "test" / "images", root / "test" / "masks", device)
    res_cyc["method"] = "U-Net Raw H&E + CycleGAN Stain Aug"

    rows = [res_base, res_cyc]
    cols = ["method", "dice", "iou", "pq", "sq", "dq", "count_error_pct", "area_error_pct", "latency_ms_per_tile", "throughput_tiles_s"]
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print("\n=== FINAL CONTROLLED RAW H&E TEST RESULTS (441 tiles) ===")
    for r in rows:
        print(
            f"{r['method']:36s} | Dice={r['dice']:.4f} IoU={r['iou']:.4f} PQ={r['pq']:.4f} "
            f"| cntErr={r['count_error_pct']:.1f}% areaErr={r['area_error_pct']:.1f}% "
            f"| {r['latency_ms_per_tile']:.1f}ms ({r['throughput_tiles_s']:.1f} tiles/s)"
        )
    print(f"Saved -> {args.out_csv}")


if __name__ == "__main__":
    main()
