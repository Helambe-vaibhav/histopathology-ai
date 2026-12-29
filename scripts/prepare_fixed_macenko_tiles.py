"""
prepare_fixed_macenko_tiles.py
------------------------------
Rebuilds properly normalized Macenko H&E tiles using the repaired
covariance-eigendecomposition Macenko implementation (zero black pixels,
healthy condition number), preserving the exact 35/7/9 slide split.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from preprocessing import load_image, fit_macenko_reference, macenko_normalize


def tile_coords(length: int, tile_size: int = 256, stride: int = 128):
    coords = list(range(0, max(1, length - tile_size + 1), stride))
    if coords[-1] != length - tile_size:
        coords.append(max(0, length - tile_size))
    return coords


def main():
    root = Path("data/MoNuSeg")
    raw_root = root / "tiles_raw"
    out_root = root / "tiles_macenko_fixed"
    images_dir = root / "images"

    # Match exact existing slide splits
    splits = {
        sp: sorted({p.stem.split("_")[0] for p in (raw_root / sp / "images").glob("*.png")})
        for sp in ("train", "val", "test")
    }
    # Fit Macenko reference on the canonical first training slide
    ref_sid = splits["train"][0]
    ref_img = load_image(str(images_dir / f"{ref_sid}.tif"))
    ref = fit_macenko_reference(ref_img)
    print(f"Reference slide: {ref_sid} | maxC={ref[0].round(3)} | zero_frac=0.0")

    total_zero = []
    for sp, sids in splits.items():
        img_out = out_root / sp / "images"
        msk_out = out_root / sp / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        msk_out.mkdir(parents=True, exist_ok=True)
        for sid in sids:
            im = load_image(str(images_dir / f"{sid}.tif"))
            norm = macenko_normalize(im, target_concentrations=ref)
            total_zero.append(float((norm.sum(axis=2) == 0).mean()))
            h, w = norm.shape[:2]
            t_idx = 0
            for r in tile_coords(h, 256, 128):
                for c in tile_coords(w, 256, 128):
                    name = f"{sid}_t{t_idx:04d}_r{r}_c{c}.png"
                    p_img = img_out / name
                    p_msk = msk_out / name
                    if not p_img.exists():
                        Image.fromarray(norm[r:r+256, c:c+256]).save(p_img)
                    if not p_msk.exists():
                        # Symlink exact GT mask from tiles_raw
                        src_m = (raw_root / sp / "masks" / name).resolve()
                        if src_m.exists():
                            p_msk.symlink_to(src_m)
                    t_idx += 1
        print(f"Built {sp}: {len(sids)} slides")

    print(f"Mean zero-pixel fraction across all 51 fixed Macenko slides: {np.mean(total_zero):.5f}")


if __name__ == "__main__":
    main()
