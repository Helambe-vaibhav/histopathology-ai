"""Unit tests for lightweight CycleGAN architecture, losses, ImagePool, and VRAM budget."""

import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cyclegan import build_cyclegan, ImagePool


def test_forward_shapes():
    G_AB, G_BA, D_A, D_B = build_cyclegan(ngf=32, ndf=32, n_residual_blocks=6)
    x = torch.randn(1, 3, 256, 256)
    fake_B = G_AB(x)
    rec_A = G_BA(fake_B)
    pred_B = D_B(fake_B)
    assert fake_B.shape == (1, 3, 256, 256)
    assert rec_A.shape == (1, 3, 256, 256)
    assert pred_B.ndim == 4 and pred_B.shape[1] == 1
    assert fake_B.min() >= -1.0 and fake_B.max() <= 1.0


def test_cycle_loss_and_backward():
    G_AB, G_BA, D_A, D_B = build_cyclegan(ngf=32, ndf=32, n_residual_blocks=6)
    mse = nn.MSELoss()
    l1 = nn.L1Loss()

    real_A = torch.randn(1, 3, 128, 128)
    real_B = torch.randn(1, 3, 128, 128)
    fake_B = G_AB(real_A)
    rec_A = G_BA(fake_B)
    id_B = G_AB(real_B)

    loss = mse(D_B(fake_B), torch.ones_like(D_B(fake_B))) + 10.0 * l1(rec_A, real_A) + 5.0 * l1(id_B, real_B)
    loss.backward()
    assert torch.isfinite(loss)


def test_image_pool():
    pool = ImagePool(pool_size=3)
    for _ in range(10):
        out = pool.query(torch.randn(1, 3, 32, 32))
        assert out.shape == (1, 3, 32, 32)
    assert len(pool.images) == 3


if __name__ == "__main__":
    test_forward_shapes()
    test_cycle_loss_and_backward()
    test_image_pool()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        G_AB, G_BA, D_A, D_B = [m.cuda() for m in build_cyclegan(ngf=32, ndf=32, n_residual_blocks=6)]
        x = torch.randn(1, 3, 256, 256, device="cuda")
        y = torch.randn(1, 3, 256, 256, device="cuda")
        fake_B = G_AB(x)
        rec_A = G_BA(fake_B)
        loss = (D_B(fake_B) - 1.0).pow(2).mean() + 10.0 * (rec_A - x).abs().mean()
        loss.backward()
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak CUDA VRAM (256x256, bs=1, ngf=32, 6 blocks): {peak_mb:.1f} MB")
        assert peak_mb < 3200, f"VRAM too high: {peak_mb:.1f} MB"
    print("All CycleGAN tests PASSED.")
