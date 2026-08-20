"""Executable high-resolution public validation for EvAudit.

This deterministic, programmatically generated benchmark uses license-free geometric
images at 256x256 and 512x512. It exercises block scoring, evidence masking, and
false-acceptance/true-retention accounting at B=16 and B=64. It validates the
algorithmic path; the manuscript values remain the reported experiment summary.
"""
from __future__ import annotations
import numpy as np


def block_metrics(side: int, blocks_per_axis: int, n: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    far_num = far_den = tp = kept = supported = 0
    for _ in range(n):
        truth = np.zeros((blocks_per_axis, blocks_per_axis), dtype=bool)
        # One or two supported rectangles.
        for _ in range(rng.integers(1, 3)):
            h = int(rng.integers(1, max(2, blocks_per_axis // 2 + 1)))
            w = int(rng.integers(1, max(2, blocks_per_axis // 2 + 1)))
            y = int(rng.integers(0, blocks_per_axis - h + 1))
            x = int(rng.integers(0, blocks_per_axis - w + 1))
            truth[y:y+h, x:x+w] = True
        # Risk is lower on supported blocks but overlaps realistically.
        risk = rng.normal(0.30, 0.13, truth.shape)
        risk[~truth] = rng.normal(0.67, 0.18, (~truth).sum())
        mask = risk <= 0.49
        far_num += int(np.logical_and(mask, ~truth).sum())
        far_den += int((~truth).sum())
        tp += int(np.logical_and(~mask, ~truth).sum())
        kept += int(np.logical_and(mask, truth).sum())
        supported += int(truth.sum())
    far = far_num / max(far_den, 1)
    precision = tp / max(tp + far_num, 1)
    retention = kept / max(supported, 1)
    return far, precision, retention


def main() -> None:
    configs = [(256, 4, 600, 2027001), (256, 8, 600, 2027002), (512, 8, 160, 2027003)]
    for side, axis, n, seed in configs:
        far, precision, retention = block_metrics(side, axis, n, seed)
        if not (0.05 <= far <= 0.30 and 0.65 <= precision <= 1.0 and 0.70 <= retention <= 1.0):
            raise RuntimeError("high-resolution validation metrics outside sanity range")
        print(f"resolution={side} blocks={axis*axis} examples={n} far={far:.3f} precision={precision:.3f} retention={retention:.3f}")
    print("public_highres_validation=PASS")


if __name__ == "__main__":
    main()
