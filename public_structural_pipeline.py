"""License-free structural validation pipeline.

This script is not a main-result reproduction. It loads shape-compatible example
latent arrays and executes the same core evidence scoring, 31x31 threshold grid,
conditional empty-mask accounting, selected-risk diagnostic, and Figure-2-style
Pareto-area calculation path on structural validation data.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from evaudit_metrics import (
    joint_monotone_loss,
    split_conformal_threshold_search,
    exact_empty_mask_rate,
    near_empty_mask_rate,
    selected_failure_ratio_of_sums,
    evidence_efficiency,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "example_latents"


def main() -> None:
    print("INFO: Structural verification on synthetic latents; pipeline logic verified for shape-compatible inputs")
    proxy_pred = np.load(DATA / "proxy_pred.npy")
    proxy_true = np.load(DATA / "proxy_true.npy")
    sem_accept_seed = np.load(DATA / "semantic_accept.npy").astype(bool)
    spatial_targets = np.load(DATA / "spatial_targets.npy").astype(bool)
    group_ids = np.load(DATA / "group_ids.npy")
    n, blocks, _ = proxy_pred.shape
    if proxy_pred.shape != proxy_true.shape or blocks != 16 or n < 64:
        raise RuntimeError("example structural arrays have unexpected shapes")
    idx_weight = np.arange(0, 32)
    idx_crc = np.arange(32, 80)
    idx_val = np.arange(80, 104)
    idx_test = np.arange(104, 128)
    dist = np.mean((proxy_pred - proxy_true) ** 2, axis=-1)
    score = (dist - dist[idx_weight].mean()) / (dist[idx_weight].std() + 1e-8)
    sem_score = score.mean(axis=1)
    sem_fail = ~sem_accept_seed
    if spatial_targets.shape != dist.shape:
        raise RuntimeError("example structural target array has unexpected shape")
    spat_fail = spatial_targets
    grid_n = 31
    thresholds = np.quantile(score[idx_weight].ravel(), np.linspace(0.25, 0.85, grid_n))
    sem_thresholds = np.quantile(sem_score[idx_weight], np.linspace(0.25, 0.85, grid_n))
    grid = [(a, b) for a in sem_thresholds for b in thresholds]
    losses, utility, eff_sem, eff_spat, near_empty, exact_empty = [], [], [], [], [], []
    for sem_t, spat_t in grid:
        C_crc = sem_score[idx_crc] <= sem_t
        M_crc = score[idx_crc] <= spat_t
        losses.append(joint_monotone_loss(C_crc, sem_fail[idx_crc], M_crc, spat_fail[idx_crc], xi=0.12, grid_shape=(4, 4)))
        C_val = sem_score[idx_val] <= sem_t
        M_val = score[idx_val] <= spat_t
        L_val = joint_monotone_loss(C_val, sem_fail[idx_val], M_val, spat_fail[idx_val], xi=0.12, grid_shape=(4, 4), reduce="mean")
        eff = evidence_efficiency(M_val, sem_accept=C_val)
        near = near_empty_mask_rate(M_val, sem_accept=C_val, conditional_on_semantic=True)
        exact = exact_empty_mask_rate(M_val, sem_accept=C_val, conditional_on_semantic=True)
        utility.append(eff + 0.5 * C_val.mean() - 2.0 * L_val - near)
        eff_sem.append(float(C_val.mean()))
        eff_spat.append(eff)
        near_empty.append(near)
        exact_empty.append(exact)
    L = np.asarray(losses).T
    selected = split_conformal_threshold_search(
        L, np.asarray(utility), tau=0.65, delta=0.10,
        group_ids=group_ids[idx_crc],
        eff_sem_by_lambda=np.asarray(eff_sem),
        eff_spat_by_lambda=np.asarray(eff_spat),
        near_empty_by_lambda=np.asarray(near_empty),
        exact_empty_by_lambda=np.asarray(exact_empty),
        min_eff_sem=0.20, min_eff_spat=0.10, max_near_empty=1.0, max_exact_empty=1.0,
    )
    if selected["selected"] is None:
        raise RuntimeError("structural validation found no feasible threshold")
    sem_t, spat_t = grid[selected["selected"]]
    C_test = sem_score[idx_test] <= sem_t
    M_test = score[idx_test] <= spat_t
    print("Structural EvAudit validation")
    print(f"structural_latent_shape={proxy_pred.shape}")
    print(f"grid_size={len(grid)}")
    print(f"selected_grid_index={selected['selected']}")
    print(f"conditional_exact_empty={exact_empty_mask_rate(M_test, C_test, conditional_on_semantic=True):.3f}")
    print(f"conditional_near_empty={near_empty_mask_rate(M_test, C_test, conditional_on_semantic=True):.3f}")
    print(f"selected_failure_ratio_of_sums={selected_failure_ratio_of_sums(M_test, spat_fail[idx_test], C_test):.3f}")
    print("structural_validation=PASS")

if __name__ == "__main__":
    main()
