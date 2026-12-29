"""
train_cyclegan.py
-----------------
Trains a 4GB-VRAM-safe CycleGAN on unpaired MoNuSeg H&E stain domains
(prepared by scripts/prepare_cyclegan_domains.py).

Saves:
    - results/checkpoints/cyclegan/cyclegan_latest.pth
    - results/checkpoints/cyclegan/cyclegan_best.pth  (lowest val/train cycle-L1 + SSIM proxy)
    - results/figures/cyclegan_samples_epXXX.png
    - results/figures/cyclegan_loss_curve.png
    - results/tables/cyclegan_metrics.csv
"""

import argparse
import csv
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from cyclegan import build_cyclegan, ImagePool
from hardware import setup_hardware


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class UnpairedStainDataset(Dataset):
    """Loads unpaired images from Domain A and Domain B manifests."""

    def __init__(self, manifest_path: str, size: int = 256, max_samples: int = 0):
        with open(manifest_path) as f:
            manifest = json.load(f)
        self.files_A = sorted(manifest["domain_a"])
        self.files_B = sorted(manifest["domain_b"])
        if max_samples > 0:
            rng = random.Random(42)
            if len(self.files_A) > max_samples:
                self.files_A = rng.sample(self.files_A, max_samples)
            if len(self.files_B) > max_samples:
                self.files_B = rng.sample(self.files_B, max_samples)

        self.tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # [0,1] -> [-1,1]
        ])

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))

    def __getitem__(self, idx):
        img_A = Image.open(self.files_A[idx % len(self.files_A)]).convert("RGB")
        # Random sample from B to ensure unpaired correspondence
        img_B = Image.open(self.files_B[random.randint(0, len(self.files_B) - 1)]).convert("RGB")
        return self.tf(img_A), self.tf(img_B)


def denorm(t: torch.Tensor) -> np.ndarray:
    """Tensor (3,H,W) in [-1,1] -> uint8 (H,W,3)."""
    arr = ((t.detach().cpu().clamp(-1, 1).permute(1, 2, 0).numpy() + 1.0) * 127.5).astype(np.uint8)
    return arr


@torch.no_grad()
def evaluate_cyclegan(G_AB, G_BA, dataset, device, n_eval: int = 32, seed: int = 42):
    """
    Stratified multi-slide evaluation:
      - Samples evenly across ALL slides in Domain A & Domain B (never files_A[:24]!)
      - Reports Cycle-L1, Identity-L1, SSIM(A, rec_A), PSNR(A, rec_A)
      - Reports LAB 1D Wasserstein distance: W(Real A, Real B) vs W(Fake B, Real B)
        to prove actual stain distribution alignment (not trivial identity collapse!)
    """
    from skimage.color import rgb2lab
    from scipy.stats import wasserstein_distance

    G_AB.eval()
    G_BA.eval()
    rng = random.Random(seed)
    n_eval = min(n_eval, len(dataset.files_A), len(dataset.files_B))
    # Stratified sample across sorted list (even stride across slides)
    idx_a = np.linspace(0, len(dataset.files_A) - 1, n_eval, dtype=int)
    idx_b = np.linspace(0, len(dataset.files_B) - 1, n_eval, dtype=int)

    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    cycle_l1s, ssims, psnrs, id_l1s = [], [], [], []
    lab_real_a, lab_real_b, lab_fake_b = [], [], []
    for ia, ib in zip(idx_a, idx_b):
        a = tf_eval(Image.open(dataset.files_A[ia]).convert("RGB")).unsqueeze(0).to(device)
        b = tf_eval(Image.open(dataset.files_B[ib]).convert("RGB")).unsqueeze(0).to(device)
        fake_b = G_AB(a)
        rec_a = G_BA(fake_b)
        id_b = G_AB(b)

        cycle_l1s.append(float((rec_a - a).abs().mean().item()))
        id_l1s.append(float((id_b - b).abs().mean().item()))

        a_u8 = denorm(a[0])
        b_u8 = denorm(b[0])
        fb_u8 = denorm(fake_b[0])
        r_u8 = denorm(rec_a[0])
        ssims.append(float(ssim_fn(a_u8, r_u8, channel_axis=2, data_range=255)))
        psnrs.append(float(psnr_fn(a_u8, r_u8, data_range=255)))

        # Subsample pixels for fast LAB Wasserstein distribution distance
        lab_real_a.append(rgb2lab(a_u8 / 255.0)[::8, ::8, :].reshape(-1, 3))
        lab_real_b.append(rgb2lab(b_u8 / 255.0)[::8, ::8, :].reshape(-1, 3))
        lab_fake_b.append(rgb2lab(fb_u8 / 255.0)[::8, ::8, :].reshape(-1, 3))

    ra = np.concatenate(lab_real_a, axis=0)
    rb = np.concatenate(lab_real_b, axis=0)
    fb = np.concatenate(lab_fake_b, axis=0)
    w_before = float(np.mean([wasserstein_distance(ra[:, c], rb[:, c]) for c in range(3)]))
    w_after = float(np.mean([wasserstein_distance(fb[:, c], rb[:, c]) for c in range(3)]))

    G_AB.train()
    G_BA.train()
    return {
        "cycle_l1": float(np.mean(cycle_l1s)),
        "identity_l1": float(np.mean(id_l1s)),
        "ssim_rec_a": float(np.mean(ssims)),
        "psnr_rec_a": float(np.mean(psnrs)),
        "lab_w_before": w_before,
        "lab_w_after": w_after,
        "lab_w_reduction_pct": float((w_before - w_after) / max(w_before, 1e-8) * 100.0),
    }


@torch.no_grad()
def save_sample_grid(G_AB, G_BA, dataset, device, out_path: Path, n_rows: int = 3):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    G_AB.eval()
    G_BA.eval()
    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    n_rows = min(n_rows, len(dataset.files_A), len(dataset.files_B))
    fig, axes = plt.subplots(n_rows, 6, figsize=(15, 2.5 * n_rows))
    titles = ["Real A", "Fake B (G_AB)", "Rec A (G_BA)", "Real B", "Fake A (G_BA)", "Rec B (G_AB)"]
    for r in range(n_rows):
        a = tf_eval(Image.open(dataset.files_A[r]).convert("RGB")).unsqueeze(0).to(device)
        b = tf_eval(Image.open(dataset.files_B[r]).convert("RGB")).unsqueeze(0).to(device)
        fb = G_AB(a)
        ra = G_BA(fb)
        fa = G_BA(b)
        rb = G_AB(fa)
        imgs = [denorm(t[0]) for t in (a, fb, ra, b, fa, rb)]
        for c, im in enumerate(imgs):
            ax = axes[r, c] if n_rows > 1 else axes[c]
            ax.imshow(im)
            ax.axis("off")
            if r == 0:
                ax.set_title(titles[c], fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    G_AB.train()
    G_BA.train()


def save_loss_curve(history, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [h["loss_G"] for h in history], label="Total G Loss")
    ax1.plot(epochs, [h["loss_D"] for h in history], label="Total D Loss")
    ax1.plot(epochs, [h["loss_cyc"] for h in history], label="Cycle L1")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("CycleGAN Training Losses")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [h["ssim_rec_a"] for h in history], label="SSIM (A vs rec_A)", color="tab:green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("SSIM")
    ax2.set_title("Structural Preservation (Cycle Reconstruction)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train lightweight CycleGAN for stain normalization.")
    parser.add_argument("--manifest", type=str, default="data/MoNuSeg/cyclegan_domains.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--decay-start", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=200, help="Max images/domain/epoch (0=all)")
    parser.add_argument("--ngf", type=int, default=32)
    parser.add_argument("--ndf", type=int, default=32)
    parser.add_argument("--n-blocks", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda-cyc", type=float, default=10.0)
    parser.add_argument("--lambda-id", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-ckpt-dir", type=str, default="results/checkpoints/cyclegan")
    parser.add_argument("--out-fig-dir", type=str, default="results/figures")
    parser.add_argument("--out-csv", type=str, default="results/tables/cyclegan_metrics.csv")
    args = parser.parse_args()

    set_seed(args.seed)
    hw_info = setup_hardware(gpu_fraction=0.90)
    device = hw_info["device"]

    ckpt_dir = Path(args.out_ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.out_fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dataset = UnpairedStainDataset(args.manifest, size=256, max_samples=args.max_samples)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    print(f"CycleGAN Dataset: A={len(dataset.files_A)}, B={len(dataset.files_B)}, steps/epoch={len(loader)}")

    G_AB, G_BA, D_A, D_B = build_cyclegan(
        ngf=args.ngf, ndf=args.ndf, n_residual_blocks=args.n_blocks
    )
    G_AB, G_BA, D_A, D_B = G_AB.to(device), G_BA.to(device), D_A.to(device), D_B.to(device)

    crit_gan = nn.MSELoss()
    crit_cyc = nn.L1Loss()
    crit_id = nn.L1Loss()

    opt_G = torch.optim.Adam(
        itertools.chain(G_AB.parameters(), G_BA.parameters()), lr=args.lr, betas=(0.5, 0.999)
    )
    opt_D = torch.optim.Adam(
        itertools.chain(D_A.parameters(), D_B.parameters()), lr=args.lr, betas=(0.5, 0.999)
    )

    def lr_lambda(epoch):
        if epoch < args.decay_start:
            return 1.0
        denom = max(1, args.epochs - args.decay_start)
        return max(0.0, 1.0 - (epoch - args.decay_start) / denom)

    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, lr_lambda)
    sched_D = torch.optim.lr_scheduler.LambdaLR(opt_D, lr_lambda)

    pool_A = ImagePool(50)
    pool_B = ImagePool(50)

    best_score = -1.0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        G_losses, D_losses, cyc_losses = [], [], []
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for real_A, real_B in pbar:
            real_A = real_A.to(device)
            real_B = real_B.to(device)

            # ---- Update Generators ----
            for p in itertools.chain(D_A.parameters(), D_B.parameters()):
                p.requires_grad = False
            opt_G.zero_grad()

            # Identity loss
            id_B = G_AB(real_B)
            loss_id_B = crit_id(id_B, real_B)
            id_A = G_BA(real_A)
            loss_id_A = crit_id(id_A, real_A)
            loss_id = 0.5 * (loss_id_A + loss_id_B)

            # Adversarial loss
            fake_B = G_AB(real_A)
            pred_fake_B = D_B(fake_B)
            loss_gan_AB = crit_gan(pred_fake_B, torch.ones_like(pred_fake_B))

            fake_A = G_BA(real_B)
            pred_fake_A = D_A(fake_A)
            loss_gan_BA = crit_gan(pred_fake_A, torch.ones_like(pred_fake_A))

            # Cycle consistency loss
            rec_A = G_BA(fake_B)
            loss_cyc_A = crit_cyc(rec_A, real_A)
            rec_B = G_AB(fake_A)
            loss_cyc_B = crit_cyc(rec_B, real_B)
            loss_cyc = 0.5 * (loss_cyc_A + loss_cyc_B)

            loss_G = (
                loss_gan_AB
                + loss_gan_BA
                + args.lambda_cyc * loss_cyc
                + args.lambda_id * loss_id
            )
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(itertools.chain(G_AB.parameters(), G_BA.parameters()), 5.0)
            opt_G.step()

            # ---- Update Discriminators ----
            for p in itertools.chain(D_A.parameters(), D_B.parameters()):
                p.requires_grad = True
            opt_D.zero_grad()

            fake_A_pool = pool_A.query(fake_A)
            pred_real_A = D_A(real_A)
            pred_fake_A = D_A(fake_A_pool.detach())
            loss_D_A = 0.5 * (
                crit_gan(pred_real_A, torch.ones_like(pred_real_A))
                + crit_gan(pred_fake_A, torch.zeros_like(pred_fake_A))
            )

            fake_B_pool = pool_B.query(fake_B)
            pred_real_B = D_B(real_B)
            pred_fake_B = D_B(fake_B_pool.detach())
            loss_D_B = 0.5 * (
                crit_gan(pred_real_B, torch.ones_like(pred_real_B))
                + crit_gan(pred_fake_B, torch.zeros_like(pred_fake_B))
            )

            loss_D = loss_D_A + loss_D_B
            loss_D.backward()
            opt_D.step()

            G_losses.append(float(loss_G.item()))
            D_losses.append(float(loss_D.item()))
            cyc_losses.append(float(loss_cyc.item()))

        sched_G.step()
        sched_D.step()

        metrics = evaluate_cyclegan(G_AB, G_BA, dataset, device, n_eval=24)
        row = {
            "epoch": epoch,
            "loss_G": round(float(np.mean(G_losses)), 4),
            "loss_D": round(float(np.mean(D_losses)), 4),
            "loss_cyc": round(float(np.mean(cyc_losses)), 4),
            "cycle_l1": round(metrics["cycle_l1"], 4),
            "identity_l1": round(metrics["identity_l1"], 4),
            "ssim_rec_a": round(metrics["ssim_rec_a"], 4),
            "psnr_rec_a": round(metrics["psnr_rec_a"], 2),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(row)
        print(
            f"[Ep {epoch:02d}/{args.epochs}] G={row['loss_G']:.3f} D={row['loss_D']:.3f} "
            f"cyc={row['loss_cyc']:.3f} | SSIM={row['ssim_rec_a']:.4f} PSNR={row['psnr_rec_a']:.2f}dB "
            f"({row['elapsed_s']:.0f}s)"
        )

        ckpt = {
            "epoch": epoch,
            "G_AB": G_AB.state_dict(),
            "G_BA": G_BA.state_dict(),
            "D_A": D_A.state_dict(),
            "D_B": D_B.state_dict(),
            "config": {
                "ngf": args.ngf,
                "ndf": args.ndf,
                "n_residual_blocks": args.n_blocks,
                "lambda_cyc": args.lambda_cyc,
                "lambda_id": args.lambda_id,
            },
            "metrics": row,
        }
        torch.save(ckpt, ckpt_dir / "cyclegan_latest.pth")
        if row["ssim_rec_a"] > best_score:
            best_score = row["ssim_rec_a"]
            torch.save(ckpt, ckpt_dir / "cyclegan_best.pth")

        if epoch == 1 or epoch == args.epochs or epoch % max(1, args.epochs // 3) == 0:
            save_sample_grid(G_AB, G_BA, dataset, device, fig_dir / f"cyclegan_samples_ep{epoch:03d}.png")

    # Save metrics CSV and loss curve
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    save_loss_curve(history, fig_dir / "cyclegan_loss_curve.png")
    print(f"Done in {time.time() - t0:.1f}s | Best SSIM(rec_A)={best_score:.4f}")
    print(f"Saved best checkpoint -> {ckpt_dir / 'cyclegan_best.pth'}")
    print(f"Saved metrics CSV     -> {args.out_csv}")


if __name__ == "__main__":
    main()
