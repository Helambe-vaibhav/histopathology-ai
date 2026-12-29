"""
prepare_cyclegan_domains.py
---------------------------
Partitions ONLY the MoNuSeg training tiles into two unpaired stain domains
(Domain A: Source, Domain B: Target) using K-Means (k=2) in CIE LAB space at
the *slide* level so no WSI leaks across domains or splits.

Val and Test splits are strictly excluded from CycleGAN training.

Outputs:
    - data/MoNuSeg/cyclegan_domains.json
    - results/figures/cyclegan_domain_samples.png
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.color import rgb2lab
from sklearn.cluster import KMeans


def slide_id_from_tile(name: str) -> str:
    """Extract parent slide ID from tile filename like 'TCGA-18-5592-01Z-00-DX1_t0000_r0_c0.png'."""
    stem = Path(name).stem
    return stem.split("_")[0]


def extract_stain_features(img_path: Path) -> np.ndarray:
    """Compute mean and std of CIE LAB channels over tissue pixels."""
    img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
    lab = rgb2lab(img)
    # Exclude very bright glass background (L > 92)
    tissue = lab[:, :, 0] < 92.0
    if tissue.sum() < 100:
        pixels = lab.reshape(-1, 3)
    else:
        pixels = lab[tissue]
    mean = pixels.mean(axis=0)
    std = pixels.std(axis=0)
    return np.concatenate([mean, std])


def save_sample_grid(domain_a, domain_b, out_path: Path, n_samples: int = 6):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pick_a = rng.choice(domain_a, size=min(n_samples, len(domain_a)), replace=False)
    pick_b = rng.choice(domain_b, size=min(n_samples, len(domain_b)), replace=False)

    fig, axes = plt.subplots(2, n_samples, figsize=(2.4 * n_samples, 5.2))
    for i, p in enumerate(pick_a):
        axes[0, i].imshow(Image.open(p).convert("RGB"))
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Domain A (Source)", loc="left", fontsize=11, fontweight="bold")
    for i, p in enumerate(pick_b):
        axes[1, i].imshow(Image.open(p).convert("RGB"))
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Domain B (Target)", loc="left", fontsize=11, fontweight="bold")
    plt.suptitle("CycleGAN Unpaired Stain Domains (MoNuSeg Train Split Only)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Build unpaired CycleGAN stain domains from MoNuSeg train tiles.")
    parser.add_argument("--data-root", type=str, default="data/MoNuSeg")
    parser.add_argument("--out-json", type=str, default="data/MoNuSeg/cyclegan_domains.json")
    parser.add_argument("--out-fig", type=str, default="results/figures/cyclegan_domain_samples.png")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    train_img_dir = data_root / "tiles" / "train" / "images"
    tile_paths = sorted(train_img_dir.glob("*.png"))
    if not tile_paths:
        raise FileNotFoundError(f"No PNG tiles found in {train_img_dir}")

    # Group tiles by slide
    slide_tiles = defaultdict(list)
    for p in tile_paths:
        slide_tiles[slide_id_from_tile(p.name)].append(p)

    slides = sorted(slide_tiles.keys())
    print(f"Found {len(tile_paths)} train tiles across {len(slides)} slides.")

    # Compute slide-level LAB stain signature (average across up to 12 tiles/slide for speed)
    rng = np.random.default_rng(args.seed)
    slide_feats = []
    for sid in slides:
        tiles = slide_tiles[sid]
        sample = tiles if len(tiles) <= 12 else list(rng.choice(tiles, size=12, replace=False))
        feats = np.stack([extract_stain_features(p) for p in sample], axis=0)
        slide_feats.append(feats.mean(axis=0))
    X = np.stack(slide_feats, axis=0)

    # Standardize features before K-Means
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    km = KMeans(n_clusters=2, random_state=args.seed, n_init=20)
    labels = km.fit_predict(X_std)

    # Assign Domain B to the cluster with lower mean L* or larger count (canonical target)
    c0_count = int((labels == 0).sum())
    c1_count = int((labels == 1).sum())
    target_label = 0 if c0_count >= c1_count else 1

    slides_a, slides_b = [], []
    domain_a, domain_b = [], []
    for sid, lbl in zip(slides, labels):
        paths_str = [str(p) for p in sorted(slide_tiles[sid])]
        if lbl == target_label:
            slides_b.append(sid)
            domain_b.extend(paths_str)
        else:
            slides_a.append(sid)
            domain_a.extend(paths_str)

    # Record cluster mean LAB stats for interpretability
    stats = {
        "domain_a_mean_lab": X[labels != target_label, :3].mean(axis=0).round(3).tolist(),
        "domain_b_mean_lab": X[labels == target_label, :3].mean(axis=0).round(3).tolist(),
        "domain_a_std_lab": X[labels != target_label, 3:].mean(axis=0).round(3).tolist(),
        "domain_b_std_lab": X[labels == target_label, 3:].mean(axis=0).round(3).tolist(),
    }

    manifest = {
        "seed": args.seed,
        "split": "train_only",
        "method": "slide_level_kmeans_lab_k2",
        "num_slides_a": len(slides_a),
        "num_slides_b": len(slides_b),
        "num_tiles_a": len(domain_a),
        "num_tiles_b": len(domain_b),
        "slides_a": slides_a,
        "slides_b": slides_b,
        "stats": stats,
        "domain_a": domain_a,
        "domain_b": domain_b,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(manifest, f, indent=2)

    save_sample_grid(domain_a, domain_b, Path(args.out_fig))

    print(f"Domain A (Source): {len(slides_a)} slides, {len(domain_a)} tiles | mean LAB={stats['domain_a_mean_lab']}")
    print(f"Domain B (Target): {len(slides_b)} slides, {len(domain_b)} tiles | mean LAB={stats['domain_b_mean_lab']}")
    print(f"Saved manifest -> {out_json}")
    print(f"Saved grid     -> {args.out_fig}")


if __name__ == "__main__":
    main()
