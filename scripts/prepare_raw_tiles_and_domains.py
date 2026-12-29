"""
prepare_raw_tiles_and_domains.py
--------------------------------
1. Extracts RAW (unnormalized) 256x256 H&E tiles (stride 128) from
   data/MoNuSeg/images/*.tif using the exact same slide-level train/val/test
   split as data/MoNuSeg/tiles/{train,val,test}/images (zero leakage).
2. Pairs each raw tile with its exact ground-truth binary mask.
3. Clusters ONLY the 35 raw train slides into two unpaired stain domains
   (Domain A: Source, Domain B: Target) via K-Means (k=2) in CIE LAB space.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.color import rgb2lab
from sklearn.cluster import KMeans


def extract_lab_features(img_path: Path) -> np.ndarray:
    img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
    lab = rgb2lab(img)
    tissue = lab[:, :, 0] < 92.0
    pixels = lab[tissue] if tissue.sum() > 200 else lab.reshape(-1, 3)
    return np.concatenate([pixels.mean(axis=0), pixels.std(axis=0)])


def tile_coords(length: int, tile_size: int = 256, stride: int = 128):
    coords = list(range(0, max(1, length - tile_size + 1), stride))
    if coords[-1] != length - tile_size:
        coords.append(max(0, length - tile_size))
    return coords


def find_mask_path(masks_dir: Path, slide_id: str) -> Path:
    candidates = [
        masks_dir / f"{slide_id}_binary.png",
        masks_dir / f"{slide_id}.png",
        masks_dir / f"{slide_id}_mask.png",
    ]
    for c in candidates:
        if c.exists():
            return c
    matches = sorted(masks_dir.glob(f"{slide_id}*"))
    # Prefer binary mask if present
    for m in matches:
        if "binary" in m.name.lower() or "bin" in m.name.lower():
            return m
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No mask found for {slide_id} in {masks_dir}")


def save_grid(domain_a, domain_b, out_path: Path, n_samples: int = 6):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pa = rng.choice(domain_a, size=min(n_samples, len(domain_a)), replace=False)
    pb = rng.choice(domain_b, size=min(n_samples, len(domain_b)), replace=False)
    fig, axes = plt.subplots(2, n_samples, figsize=(2.4 * n_samples, 5.2))
    for i, p in enumerate(pa):
        axes[0, i].imshow(Image.open(p).convert("RGB"))
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Raw Domain A (Source)", loc="left", fontsize=10, fontweight="bold")
    for i, p in enumerate(pb):
        axes[1, i].imshow(Image.open(p).convert("RGB"))
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Raw Domain B (Target)", loc="left", fontsize=10, fontweight="bold")
    plt.suptitle("Raw Unnormalized H&E Stain Domains (MoNuSeg Train Split Only)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path("data/MoNuSeg")
    images_dir = root / "images"
    masks_dir = root / "masks"
    out_root = root / "tiles_raw"

    # Match exact existing slide splits
    splits = {}
    for sp in ("train", "val", "test"):
        sids = sorted({p.stem.split("_")[0] for p in (root / "tiles" / sp / "images").glob("*.png")})
        splits[sp] = sids
        print(f"Split {sp}: {len(sids)} slides")

    slide_tiles = defaultdict(list)
    for sp, sids in splits.items():
        img_out = out_root / sp / "images"
        msk_out = out_root / sp / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        msk_out.mkdir(parents=True, exist_ok=True)
        for sid in sids:
            tif = images_dir / f"{sid}.tif"
            if not tif.exists():
                tif = next(images_dir.glob(f"{sid}.*"))
            msk_path = find_mask_path(masks_dir, sid)

            im = np.asarray(Image.open(tif).convert("RGB"), dtype=np.uint8)
            mk = np.asarray(Image.open(msk_path).convert("L"))
            mk_bin = ((mk > 0).astype(np.uint8) * 255)

            h, w = im.shape[:2]
            rs = tile_coords(h, 256, 128)
            cs = tile_coords(w, 256, 128)
            t_idx = 0
            for r in rs:
                for c in cs:
                    name = f"{sid}_t{t_idx:04d}_r{r}_c{c}.png"
                    p_img = img_out / name
                    p_msk = msk_out / name
                    if not p_img.exists():
                        Image.fromarray(im[r:r+256, c:c+256]).save(p_img)
                    if not p_msk.exists():
                        Image.fromarray(mk_bin[r:r+256, c:c+256]).save(p_msk)
                    if sp == "train":
                        slide_tiles[sid].append(p_img)
                    t_idx += 1

    # Slide-level LAB K-Means clustering on train slides ONLY
    slides = sorted(slide_tiles.keys())
    rng = np.random.default_rng(42)
    feats = []
    for sid in slides:
        tiles = slide_tiles[sid]
        sample = tiles if len(tiles) <= 10 else list(rng.choice(tiles, size=10, replace=False))
        feats.append(np.stack([extract_lab_features(p) for p in sample], axis=0).mean(axis=0))
    X = np.stack(feats, axis=0)
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    labels = KMeans(n_clusters=2, random_state=42, n_init=20).fit_predict(X_std)

    c0, c1 = int((labels == 0).sum()), int((labels == 1).sum())
    target_lbl = 0 if c0 >= c1 else 1

    slides_a, slides_b, dom_a, dom_b = [], [], [], []
    for sid, lbl in zip(slides, labels):
        paths_str = [str(p) for p in sorted(slide_tiles[sid])]
        if lbl == target_lbl:
            slides_b.append(sid)
            dom_b.extend(paths_str)
        else:
            slides_a.append(sid)
            dom_a.extend(paths_str)

    stats = {
        "domain_a_mean_lab": X[labels != target_lbl, :3].mean(axis=0).round(3).tolist(),
        "domain_b_mean_lab": X[labels == target_lbl, :3].mean(axis=0).round(3).tolist(),
        "domain_a_std_lab": X[labels != target_lbl, 3:].mean(axis=0).round(3).tolist(),
        "domain_b_std_lab": X[labels == target_lbl, 3:].mean(axis=0).round(3).tolist(),
    }

    manifest = {
        "seed": 42,
        "split": "train_only_raw_he",
        "method": "slide_level_kmeans_lab_k2_raw",
        "num_slides_a": len(slides_a),
        "num_slides_b": len(slides_b),
        "num_tiles_a": len(dom_a),
        "num_tiles_b": len(dom_b),
        "slides_a": slides_a,
        "slides_b": slides_b,
        "stats": stats,
        "domain_a": dom_a,
        "domain_b": dom_b,
    }
    out_json = root / "cyclegan_raw_domains.json"
    with open(out_json, "w") as f:
        json.dump(manifest, f, indent=2)

    out_fig = Path("results/figures/cyclegan_raw_domain_samples.png")
    save_grid(dom_a, dom_b, out_fig)

    print(f"Raw Domain A (Source): {len(slides_a)} slides, {len(dom_a)} tiles | mean LAB={stats['domain_a_mean_lab']}")
    print(f"Raw Domain B (Target): {len(slides_b)} slides, {len(dom_b)} tiles | mean LAB={stats['domain_b_mean_lab']}")
    print(f"Saved -> {out_json} and {out_fig}")


if __name__ == "__main__":
    main()
