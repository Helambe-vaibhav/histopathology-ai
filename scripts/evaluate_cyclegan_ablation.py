"""
evaluate_cyclegan_ablation.py
-----------------------------
Evaluates the existing trained U-Net checkpoint on MoNuSeg test tiles under:
    1. Raw / Existing Test Tiles (Macenko baseline)
    2. CycleGAN Stain-Normalized Test Tiles (G_AB: A -> B)

Computes Dice, IoU, Precision, Recall, Panoptic Quality (PQ/SQ/DQ),
count error, area error, inference latency, and saves:
    - results/tables/ablation_cyclegan.csv
    - results/figures/cyclegan_vs_macenko_comparison.png
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity as ssim_fn

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from models import build_model
from cyclegan import CycleGANStainNormalizer
from metrics import dice as dice_metric, iou as iou_metric, panoptic_quality
from instances import binary_to_instances


def mean_lab_distance(img_a: np.ndarray, img_b: np.ndarray) -> float:
    la = rgb2lab(np.clip(img_a, 0, 1)).mean(axis=(0, 1))
    lb = rgb2lab(np.clip(img_b, 0, 1)).mean(axis=(0, 1))
    return float(np.linalg.norm(la - lb))


@torch.no_grad()
def evaluate_mode(model, tile_paths, mask_dir, device, threshold=0.40, normalizer=None, min_distance=10):
    dices, ious, pqs, sqs, dqs = [], [], [], [], []
    count_errs, area_errs, lat_ms = [], [], []

    for p in tile_paths:
        img_np = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        gt_bin = (np.asarray(Image.open(mask_dir / p.name).convert("L")) > 127).astype(np.uint8)

        t0 = time.perf_counter()
        if normalizer is not None:
            img_in = normalizer.normalize_np(img_np)
        else:
            img_in = img_np

        x = torch.from_numpy(img_in).permute(2, 0, 1).unsqueeze(0).to(device)
        prob = torch.sigmoid(model(x)).squeeze().cpu().numpy()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_bin = (prob >= threshold).astype(np.uint8)
        dices.append(float(dice_metric(pred_bin, gt_bin)))
        ious.append(float(iou_metric(pred_bin, gt_bin)))

        gt_inst = binary_to_instances(gt_bin, min_distance=min_distance)
        pred_inst = binary_to_instances(pred_bin, min_distance=min_distance)
        pq_res = panoptic_quality(gt_inst, pred_inst)
        pqs.append(float(pq_res["pq"]))
        sqs.append(float(pq_res["sq"]))
        dqs.append(float(pq_res["dq"]))

        gt_cnt = int(gt_inst.max())
        pr_cnt = int(pred_inst.max())
        if gt_cnt > 0:
            count_errs.append(abs(pr_cnt - gt_cnt) / gt_cnt)
        gt_area = float(gt_bin.sum())
        pr_area = float(pred_bin.sum())
        if gt_area > 0:
            area_errs.append(abs(pr_area - gt_area) / gt_area)

    avg_lat = float(np.mean(lat_ms))
    return {
        "dice": round(float(np.mean(dices)), 4),
        "iou": round(float(np.mean(ious)), 4),
        "pq": round(float(np.mean(pqs)), 4),
        "sq": round(float(np.mean(sqs)), 4),
        "dq": round(float(np.mean(dqs)), 4),
        "count_error_pct": round(float(np.mean(count_errs)) * 100.0, 2),
        "area_error_pct": round(float(np.mean(area_errs)) * 100.0, 2),
        "latency_ms_per_tile": round(avg_lat, 2),
        "throughput_tiles_s": round(1000.0 / max(avg_lat, 1e-6), 2),
    }


@torch.no_grad()
def save_comparison_figure(model, normalizer, tile_paths, mask_dir, device, threshold, out_path: Path, n_rows: int = 4):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    picks = tile_paths[:n_rows]
    fig, axes = plt.subplots(n_rows, 4, figsize=(12, 3.0 * n_rows))
    titles = ["Macenko Baseline Tile", "CycleGAN Normalized", "GT Mask", "CycleGAN Pred Overlay"]

    for r, p in enumerate(picks):
        raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        cyc = normalizer.normalize_np(raw)
        gt = (np.asarray(Image.open(mask_dir / p.name).convert("L")) > 127).astype(np.uint8)

        x = torch.from_numpy(cyc).permute(2, 0, 1).unsqueeze(0).to(device)
        pred = (torch.sigmoid(model(x)).squeeze().cpu().numpy() >= threshold).astype(np.uint8)

        overlay = cyc.copy()
        tp = (pred == 1) & (gt == 1)
        fp = (pred == 1) & (gt == 0)
        fn = (pred == 0) & (gt == 1)
        overlay[tp] = 0.5 * overlay[tp] + 0.5 * np.array([0.0, 1.0, 0.0])
        overlay[fp] = 0.5 * overlay[fp] + 0.5 * np.array([1.0, 0.0, 0.0])
        overlay[fn] = 0.5 * overlay[fn] + 0.5 * np.array([0.0, 0.4, 1.0])

        panels = [raw, cyc, gt, overlay]
        for c, img in enumerate(panels):
            ax = axes[r, c] if n_rows > 1 else axes[c]
            if c == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(np.clip(img, 0, 1))
            ax.axis("off")
            if r == 0:
                ax.set_title(titles[c], fontsize=10, fontweight="bold")
    plt.suptitle("Macenko vs. CycleGAN Stain Normalization (TP=Green, FP=Red, FN=Blue)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unet-ckpt", type=str, default="results/checkpoints/unet_best.pth")
    parser.add_argument("--cyclegan-ckpt", type=str, default="results/checkpoints/cyclegan/cyclegan_best.pth")
    parser.add_argument("--test-img-dir", type=str, default="data/MoNuSeg/tiles/test/images")
    parser.add_argument("--test-mask-dir", type=str, default="data/MoNuSeg/tiles/test/masks")
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--max-tiles", type=int, default=80, help="0=all test tiles")
    parser.add_argument("--out-csv", type=str, default="results/tables/ablation_cyclegan.csv")
    parser.add_argument("--out-fig", type=str, default="results/figures/cyclegan_vs_macenko_comparison.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model({"type": "unet"})
    ckpt = torch.load(args.unet_ckpt, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.to(device).eval()

    normalizer = CycleGANStainNormalizer(args.cyclegan_ckpt, device=str(device))

    tile_paths = sorted(Path(args.test_img_dir).glob("*.png"))
    if args.max_tiles > 0:
        tile_paths = tile_paths[:args.max_tiles]
    mask_dir = Path(args.test_mask_dir)
    print(f"Evaluating on {len(tile_paths)} MoNuSeg test tiles...")

    res_base = evaluate_mode(model, tile_paths, mask_dir, device, threshold=args.threshold, normalizer=None)
    res_base["method"] = "Macenko Baseline (existing tiles)"

    res_cyc = evaluate_mode(model, tile_paths, mask_dir, device, threshold=args.threshold, normalizer=normalizer)
    res_cyc["method"] = "CycleGAN Stain Norm (G_AB)"

    rows = [res_base, res_cyc]
    cols = ["method", "dice", "iou", "pq", "sq", "dq", "count_error_pct", "area_error_pct", "latency_ms_per_tile", "throughput_tiles_s"]
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    save_comparison_figure(model, normalizer, tile_paths, mask_dir, device, args.threshold, Path(args.out_fig))

    for r in rows:
        print(
            f"{r['method']:34s} | Dice={r['dice']:.4f} IoU={r['iou']:.4f} PQ={r['pq']:.4f} "
            f"| cntErr={r['count_error_pct']:.1f}% areaErr={r['area_error_pct']:.1f}% "
            f"| {r['latency_ms_per_tile']:.1f}ms ({r['throughput_tiles_s']:.1f} tiles/s)"
        )
    print(f"Saved ablation CSV -> {args.out_csv}")
    print(f"Saved figure       -> {args.out_fig}")


if __name__ == "__main__":
    main()
