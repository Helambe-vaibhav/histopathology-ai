"""
prepare_data.py
---------------
Single unified MoNuSeg data preparation CLI (zero duplication):
  - raw      : Extract raw unnormalized 256x256 (stride 128) H&E tiles + GT masks
  - macenko  : Build bug-fixed Macenko-normalized tiles (0.0% black pixels)
  - domains  : Partition train-only raw slides into 2 unpaired LAB stain domains
  - all      : Run all three steps sequentially

Usage:
    python scripts/prepare_data.py --mode all
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from preprocessing import load_image, fit_macenko_reference, macenko_normalize


def tile_coords(length: int, tile_size: int = 256, stride: int = 128):
    coords = list(range(0, max(1, length - tile_size + 1), stride))
    if coords[-1] != length - tile_size:
        coords.append(max(0, length - tile_size))
    return coords


def get_splits(root: Path) -> dict:
    """Read canonical slide-level train/val/test split (35 / 7 / 9)."""
    ref_dir = root / "tiles_raw" if (root / "tiles_raw").exists() else root / "tiles"
    return {
        sp: sorted({p.stem.split("_")[0] for p in (ref_dir / sp / "images").glob("*.png")})
        for sp in ("train", "val", "test")
    }


def find_mask_path(masks_dir: Path, slide_id: str) -> Path:
    for cand in (f"{slide_id}_binary.png", f"{slide_id}.png", f"{slide_id}_mask.png"):
        p = masks_dir / cand
        if p.exists():
            return p
    matches = sorted(masks_dir.glob(f"{slide_id}*"))
    for m in matches:
        if "bin" in m.name.lower():
            return m
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No mask found for {slide_id} in {masks_dir}")


def build_tiles(root: Path, splits: dict, normalize: bool = False):
    images_dir, masks_dir = root / "images", root / "masks"
    out_root = root / ("tiles_macenko_fixed" if normalize else "tiles_raw")
    ref = None
    if normalize:
        ref_sid = splits["train"][0]
        ref = fit_macenko_reference(load_image(str(images_dir / f"{ref_sid}.tif")))
        print(f"Macenko ref slide: {ref_sid} | maxC={ref[0].round(3)}")

    zero_fracs = []
    for sp, sids in splits.items():
        img_out, msk_out = out_root / sp / "images", out_root / sp / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        msk_out.mkdir(parents=True, exist_ok=True)
        for sid in sids:
            im = load_image(str(images_dir / f"{sid}.tif"))
            if normalize:
                im = macenko_normalize(im, target_concentrations=ref)
                zero_fracs.append(float((im.sum(axis=2) == 0).mean()))
            mk_bin = (np.asarray(Image.open(find_mask_path(masks_dir, sid)).convert("L")) > 0).astype(np.uint8) * 255
            h, w = im.shape[:2]
            t_idx = 0
            for r in tile_coords(h):
                for c in tile_coords(w):
                    name = f"{sid}_t{t_idx:04d}_r{r}_c{c}.png"
                    p_img, p_msk = img_out / name, msk_out / name
                    if not p_img.exists():
                        Image.fromarray(im[r:r+256, c:c+256]).save(p_img)
                    if not p_msk.exists():
                        Image.fromarray(mk_bin[r:r+256, c:c+256]).save(p_msk)
                    t_idx += 1
        print(f"[{'macenko' if normalize else 'raw'}] Built {sp}: {len(sids)} slides -> {out_root / sp}")
    if zero_fracs:
        print(f"[macenko] Mean zero-pixel fraction: {np.mean(zero_fracs):.5f}")


def build_domains(root: Path, seed: int = 42):
    train_img_dir = root / "tiles_raw" / "train" / "images"
    slide_tiles = defaultdict(list)
    for p in sorted(train_img_dir.glob("*.png")):
        slide_tiles[p.stem.split("_")[0]].append(p)

    slides = sorted(slide_tiles.keys())
    rng = np.random.default_rng(seed)
    feats = []
    for sid in slides:
        tiles = slide_tiles[sid]
        sample = tiles if len(tiles) <= 10 else list(rng.choice(tiles, size=10, replace=False))
        f_list = []
        for p in sample:
            lab = rgb2lab(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0)
            tissue = lab[:, :, 0] < 92.0
            pix = lab[tissue] if tissue.sum() > 200 else lab.reshape(-1, 3)
            f_list.append(np.concatenate([pix.mean(axis=0), pix.std(axis=0)]))
        feats.append(np.stack(f_list).mean(axis=0))

    X = np.stack(feats)
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    labels = KMeans(n_clusters=2, random_state=seed, n_init=20).fit_predict(X_std)
    target = 0 if (labels == 0).sum() >= (labels == 1).sum() else 1

    sa, sb, da, db = [], [], [], []
    for sid, lbl in zip(slides, labels):
        ps = [str(p) for p in sorted(slide_tiles[sid])]
        if lbl == target:
            sb.append(sid); db.extend(ps)
        else:
            sa.append(sid); da.extend(ps)

    manifest = {
        "seed": seed, "split": "train_only_raw_he", "method": "slide_level_kmeans_lab_k2_raw",
        "num_slides_a": len(sa), "num_slides_b": len(sb),
        "num_tiles_a": len(da), "num_tiles_b": len(db),
        "slides_a": sa, "slides_b": sb,
        "domain_a": da, "domain_b": db,
    }
    out = root / "cyclegan_raw_domains.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(f"[domains] A={len(sa)} slides ({len(da)} tiles) | B={len(sb)} slides ({len(db)} tiles) -> {out}")


def main():
    parser = argparse.ArgumentParser(description="Unified MoNuSeg dataset & stain-domain builder.")
    parser.add_argument("--data-root", type=str, default="data/MoNuSeg")
    parser.add_argument("--mode", choices=["raw", "macenko", "domains", "all"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.data_root)
    splits = get_splits(root)
    if args.mode in ("raw", "all"):
        build_tiles(root, splits, normalize=False)
    if args.mode in ("macenko", "all"):
        build_tiles(root, splits, normalize=True)
    if args.mode in ("domains", "all"):
        build_domains(root, seed=args.seed)


if __name__ == "__main__":
    main()
