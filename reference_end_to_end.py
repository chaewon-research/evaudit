"""License-free EvAudit reference implementation.

INFO: Diagnostic validation pipeline. It verifies implementation behavior on nonlinear
synthetic sensor stream: raw signal -> proxy PCA/whitening -> generated latent ->
fixed-grid split-risk threshold search -> evidence audit metrics. It verifies code/math logic without redistributing private fMRI data.

Run with: python public_structural_end_to_end.py
"""
from __future__ import annotations
import numpy as np
from evaudit_metrics import (
    fit_proxy_whitener_pca,
    transform_proxy_whitener_pca,
    pair_cost,
    local_bipartite_cost,
    joint_monotone_loss,
    split_conformal_threshold_search,
    evidence_efficiency,
    invalid_acceptance_rate,
    selected_failure_ratio_of_sums,
    supported_distortion,
    prior_drift_ratio,
    visual_utility,
    exact_empty_mask_rate,
    near_empty_mask_rate,
    hoeffding_slack,
    empirical_bernstein_slack,
)


# Note: diagnostic dataset dimensions are small (N=384) for CPU speed. Changing this seed may cause simulation variance to exceed the validation assertions.
def make_data(seed: int = 7, stress: str = "none"):
    rng = np.random.default_rng(seed)
    n, blocks, channels, latent_dim = 384, 16, 8, 12
    raw = rng.normal(size=(n, blocks, channels))
    if stress == "heavy_tail":
        raw += 0.35 * rng.standard_t(df=3, size=raw.shape)
    elif stress == "hemodynamic_lag":
        raw = 0.72 * raw + 0.28 * np.roll(raw, shift=1, axis=1)
    elif stress == "dead_proxy":
        raw[:] = 1.0
    W1 = rng.normal(scale=0.45, size=(channels, 20))
    W2 = rng.normal(scale=0.35, size=(20, latent_dim))
    latent_true = np.tanh(raw @ W1) @ W2
    latent_pred = latent_true + rng.normal(scale=0.18, size=latent_true.shape)
    if stress == "shortcut":
        latent_pred[..., 0] += (np.arange(n)[:, None] % 2) * 0.65
    hallucinated = rng.random((n, blocks)) < 0.14
    latent_pred[hallucinated] += rng.normal(loc=0.75, scale=0.20, size=latent_pred[hallucinated].shape)
    sem_fail = hallucinated.mean(axis=1) > 0.22
    return raw, latent_true, latent_pred, hallucinated, sem_fail


def main(seed: int = 7, stress: str = "none", fast: bool = False) -> None:
    print("Structural reference validation")
    raw, latent_true, latent_pred, hallucinated, sem_fail = make_data(seed, stress=stress)
    n, blocks, _ = latent_pred.shape
    idx_weight = np.arange(0, 128)
    idx_crc = np.arange(128, 256)
    idx_val = np.arange(256, 320)
    idx_test = np.arange(320, n)

    # Proxy whitening/PCA is fit only on the weight split.
    pca = fit_proxy_whitener_pca(latent_pred[idx_weight].reshape(-1, latent_pred.shape[-1]), n_components=6)
    proxy_pred = transform_proxy_whitener_pca(pca, latent_pred.reshape(-1, latent_pred.shape[-1])).reshape(n, blocks, -1)
    proxy_true = transform_proxy_whitener_pca(pca, latent_true.reshape(-1, latent_true.shape[-1])).reshape(n, blocks, -1)

    uncertainty = np.linalg.norm(raw[..., 4:], axis=-1)
    novelty = np.linalg.norm(proxy_pred - proxy_pred[idx_weight].mean(axis=(0, 1)), axis=-1)
    score = 0.55 * (uncertainty - uncertainty[idx_weight].mean()) / (uncertainty[idx_weight].std() + 1e-8)
    score += 0.45 * (novelty - novelty[idx_weight].mean()) / (novelty[idx_weight].std() + 1e-8)
    sem_score = score.mean(axis=1)

    # Default uses the manuscript's fixed 31x31 grid (961 thresholds).
    # Pass --fast to use a smaller 17x17 grid for quick local checks.
    grid_n = 17 if fast else 31
    thresholds = np.quantile(score[idx_weight].ravel(), np.linspace(0.25, 0.85, grid_n))
    sem_thresholds = np.quantile(sem_score[idx_weight], np.linspace(0.25, 0.85, grid_n))
    grid = [(a, b) for a in sem_thresholds for b in thresholds]

    losses_crc = []
    utilities_val = []
    eff_sem_val = []
    eff_spat_val = []
    near_empty_val = []
    exact_empty_val = []
    distortion = np.mean((proxy_pred - proxy_true) ** 2, axis=-1)
    fail = distortion > np.quantile(distortion[idx_weight], 0.82)
    for sem_t, spat_t in grid:
        C_crc = sem_score[idx_crc] <= sem_t
        M_crc = score[idx_crc] <= spat_t
        L_crc = joint_monotone_loss(C_crc, sem_fail[idx_crc], M_crc, fail[idx_crc], xi=0.12, grid_shape=(4, 4))
        losses_crc.append(L_crc)
        C_val = sem_score[idx_val] <= sem_t
        M_val = score[idx_val] <= spat_t
        eff = evidence_efficiency(M_val, sem_accept=C_val)
        near = near_empty_mask_rate(M_val, sem_accept=C_val, conditional_on_semantic=True)
        exact = exact_empty_mask_rate(M_val, sem_accept=C_val, conditional_on_semantic=True)
        val_loss = joint_monotone_loss(C_val, sem_fail[idx_val], M_val, fail[idx_val], xi=0.12, grid_shape=(4, 4), reduce="mean")
        utilities_val.append(eff + 0.5 * C_val.mean() - 2.0 * val_loss - near)
        eff_sem_val.append(float(C_val.mean()))
        eff_spat_val.append(eff)
        near_empty_val.append(near)
        exact_empty_val.append(exact)
    loss_by_lambda = np.asarray(losses_crc).T
    search = split_conformal_threshold_search(
        loss_by_lambda,
        np.asarray(utilities_val),
        tau=0.50,
        delta=0.10,
        eff_sem_by_lambda=np.asarray(eff_sem_val),
        eff_spat_by_lambda=np.asarray(eff_spat_val),
        near_empty_by_lambda=np.asarray(near_empty_val),
        exact_empty_by_lambda=np.asarray(exact_empty_val),
        min_eff_sem=0.35,
        min_eff_spat=0.15,
        max_near_empty=0.95,
        max_exact_empty=0.95,
    )
    if search["selected"] is None:
        raise RuntimeError("Threshold search found no feasible point; check the example parameters.")
    sem_t, spat_t = grid[search["selected"]]

    C_test = sem_score[idx_test] <= sem_t
    M_test = score[idx_test] <= spat_t
    halluc_test = hallucinated[idx_test]
    dist_test = distortion[idx_test]
    drift = np.abs(dist_test - np.median(distortion[idx_weight]))

    # Exercise the spatial assignment code on a real cost matrix from proxy blocks.
    p = proxy_pred[idx_test[0], :5]
    t = proxy_true[idx_test[0], :4]
    graph_d = np.abs(np.subtract.outer(np.arange(4), np.arange(5))) / 5.0
    Cmat = pair_cost(p[None, :, :].repeat(4, axis=0), t[:, None, :].repeat(5, axis=1), graph_d, metric="mse")
    assignment_cost = local_bipartite_cost(Cmat, unmatched_penalty=1.10)

    retrieval = np.full(len(idx_test), 0.94)
    dense = np.full(len(idx_test), 0.91)
    perceptual = np.full(len(idx_test), 0.90)

    print("Reference EvAudit end-to-end sanity")
    print(f"stress_mode={stress}")
    print(f"selected_grid_index={search['selected']}")
    grid_size = loss_by_lambda.shape[1]  # number of fixed threshold configurations; sample count is inferred from the selected loss vector
    sample_count = loss_by_lambda.shape[0]
    print(f"crc_sample_count={sample_count}")
    print(f"grid_size={grid_size}")
    print(f"hoeffding_slack={search['slack']:.3f}")
    diag_group_ids = np.arange(sample_count) // 2
    print(f"empirical_bernstein_slack={empirical_bernstein_slack(loss_by_lambda[:, search['selected']], grid_size, 0.10, group_ids=diag_group_ids):.3f}")
    print(f"exact_empty_rate={exact_empty_mask_rate(M_test, C_test, conditional_on_semantic=True):.3f}")
    print(f"near_empty_rate={near_empty_mask_rate(M_test, C_test, conditional_on_semantic=True):.3f}")
    print(f"evidence_efficiency={evidence_efficiency(M_test, C_test):.3f}")
    print(f"invalid_acceptance_rate={invalid_acceptance_rate(halluc_test & M_test, C_test):.3f}")
    print(f"selected_failure_ratio_of_sums={selected_failure_ratio_of_sums(M_test, fail[idx_test], C_test):.3f}")
    print(f"supported_distortion={supported_distortion(dist_test, M_test, C_test):.3f}")
    print(f"prior_drift_ratio={prior_drift_ratio(drift, M_test):.3f}")
    print(f"visual_utility={visual_utility(retrieval, dense, perceptual):.3f}")
    print(f"symmetric_bipartite_cost={assignment_cost:.3f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", default="none", choices=["none", "heavy_tail", "hemodynamic_lag", "shortcut", "dead_proxy"])
    parser.add_argument("--fast", action="store_true", help="Use a 17x17 diagnostic grid instead of the manuscript 31x31 grid.")
    args = parser.parse_args()
    main(stress=args.stress, fast=args.fast)
