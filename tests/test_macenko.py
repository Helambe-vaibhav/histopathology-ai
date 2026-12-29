"""
Regression tests for Macenko stain normalization & unified config dispatcher.
Guards against the v1 sign-flip collinearity bug (det ~ 3.6e-5, 35-42% black pixels).
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from preprocessing import load_image, fit_macenko_reference, macenko_normalize, apply_stain_normalization


def test_macenko_no_collinearity_or_black_pixels():
    img_dir = Path("data/MoNuSeg/images")
    if not img_dir.exists():
        print("Skipping slide test (data/MoNuSeg/images not present).")
        return
    slide = sorted(img_dir.glob("*.tif"))[0]
    im = load_image(str(slide))
    maxC, HE = fit_macenko_reference(im)

    # Guard 1: Stain vectors must be well-separated (not collinear)
    cos_sim = abs(float(np.dot(HE[0], HE[1])))
    assert cos_sim < 0.985, f"Macenko stain vectors collapsed (|dot|={cos_sim:.4f})"

    # Guard 2: Max concentrations must stay physically bounded (not 40-54!)
    assert np.all(maxC < 10.0), f"Macenko maxC blew up: {maxC}"

    # Guard 3: Self-normalized slide must not contain collapsed black regions
    norm = macenko_normalize(im, target_concentrations=(maxC, HE))
    zero_frac = float((norm.sum(axis=2) == 0).mean())
    assert zero_frac < 0.01, f"Macenko produced too many black pixels: {zero_frac:.4f}"

    # Guard 4: Config dispatcher modes
    patch = im[:128, :128]
    out_none = apply_stain_normalization(patch, {"data": {"stain_norm": "none"}})
    out_mac = apply_stain_normalization(patch, {"data": {"stain_norm": "macenko"}}, macenko_ref=(maxC, HE))
    assert np.array_equal(out_none, patch)
    assert out_mac.shape == patch.shape and out_mac.dtype == np.uint8


if __name__ == "__main__":
    test_macenko_no_collinearity_or_black_pixels()
    print("All Macenko regression tests PASSED.")
