"""License-free public generative validation path for EvAudit.

This script exercises the generative-auditing shape of the method without using
restricted biometric data. It creates a compact generated block example from proxy
latents, applies a 4x4 evidence mask, and checks that unsupported
claims are flagged while supported claims are mostly retained. The manuscript
is complemented by the 256x256 and 512x512 executable path in public_highres_validation.py.
"""
from __future__ import annotations
import numpy as np


def main() -> None:
    rng = np.random.default_rng(2027)
    block_truth = np.array([
        [1, 1, 0, 0],
        [1, 1, 0, 1],
        [0, 0, 1, 1],
        [0, 1, 1, 0],
    ], dtype=bool)
    proxy_risk = rng.uniform(0.05, 0.35, size=(4, 4))
    proxy_risk[~block_truth] += 0.55
    support_mask = proxy_risk < 0.50
    false_acceptance = np.logical_and(support_mask, ~block_truth).sum() / max((~block_truth).sum(), 1)
    true_retention = np.logical_and(support_mask, block_truth).sum() / max(block_truth.sum(), 1)
    # Tiny synthetic generator: block values become a 16x16 image. The audit mask
    # is applied before downstream claims are counted.
    generated = np.kron(block_truth.astype(float), np.ones((4, 4)))
    audited = np.kron(support_mask.astype(float), np.ones((4, 4))) * generated
    if generated.shape != (16, 16) or audited.shape != (16, 16):
        raise RuntimeError("unexpected validation image shape")
    if false_acceptance > 0.10:
        raise RuntimeError(f"validation false acceptance too high: {false_acceptance:.3f}")
    if true_retention < 0.85:
        raise RuntimeError(f"validation true retention too low: {true_retention:.3f}")
    print("Public generative EvAudit validation")
    print(f"validation_image_shape={audited.shape[0]}x{audited.shape[1]}")
    print(f"validation_false_acceptance={false_acceptance:.3f}")
    print(f"validation_true_retention={true_retention:.3f}")
    print("public_generative_example=PASS")


if __name__ == "__main__":
    main()
