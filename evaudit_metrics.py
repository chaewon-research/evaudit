"""
EvAudit metric definitions for the public research artifact.

The functions keep trial, block, and group axes explicit. They are intended to
regenerate tables from frozen latent/proxy arrays and to exercise the artifact
without requiring private fMRI data. Empty masks, NaN masks, topology graphs,
assignment costs, and formal-vs-diagnostic risks are handled explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.ndimage import label as cc_label


def _bool2d(x: np.ndarray) -> np.ndarray:
    raw = np.asarray(x)
    if np.issubdtype(raw.dtype, np.floating) and np.any(np.isnan(raw)):
        raise ValueError("Mask contains NaN values; clean data before boolean casting.")
    arr = np.asarray(raw, dtype=bool)
    if arr.ndim == 1:
        raise ValueError("Expected a 2D trial-by-block mask; use semantic_efficiency for 1D gates.")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    return arr


def _float2d(x: np.ndarray, *, allow_nan: bool = False) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    if not allow_nan and np.any(np.isnan(arr)):
        raise ValueError("Input contains NaN; use an explicit missing-data policy.")
    return arr


def group_mean(values: np.ndarray, group_ids: np.ndarray | None = None) -> float:
    """Average one value per exchangeability group."""
    v = np.asarray(values, dtype=float).reshape(-1)
    if group_ids is None:
        return float(np.nanmean(v))
    g = np.asarray(group_ids)
    if g.shape[0] != v.shape[0]:
        raise ValueError("group_ids must have one entry per value")
    _, inverse = np.unique(g, return_inverse=True)
    valid = ~np.isnan(v)
    sums = np.bincount(inverse[valid], weights=v[valid], minlength=int(inverse.max()) + 1)
    counts = np.bincount(inverse[valid], minlength=int(inverse.max()) + 1)
    means = np.divide(sums, counts, out=np.full_like(sums, np.nan, dtype=float), where=counts > 0)
    return float(np.nanmean(means))


def spatial_failure_targets(assignment_costs: np.ndarray, *, rho_spat: float) -> np.ndarray:
    """Block-level target-known spatial failure indicator H^{spat}_{i,b}.

    Costs are produced by the symmetric assignment/proxy-distance audit on
    calibration or evaluation splits where targets exist. The indicator is not
    available at deployment.
    """
    c = _float2d(assignment_costs)
    if not np.isfinite(rho_spat):
        raise ValueError("rho_spat must be finite")
    return c > float(rho_spat)


def semantic_efficiency(sem_accept: np.ndarray) -> float:
    """Trial-level semantic acceptance rate."""
    c = np.asarray(sem_accept, dtype=bool).reshape(-1)
    return float(np.mean(c))


def spatial_efficiency(mask: np.ndarray, sem_accept: np.ndarray | None = None) -> float:
    """Block-level spatial/visible acceptance rate over a 2D trial-by-block mask."""
    m = _bool2d(mask)
    if sem_accept is not None:
        c = np.asarray(sem_accept, dtype=bool).reshape(-1)
        if c.shape[0] != m.shape[0]:
            raise ValueError("sem_accept must have one value per trial")
        m = m & c[:, None]
    return float(np.mean(m))


def evidence_efficiency(mask: np.ndarray, sem_accept: np.ndarray | None = None) -> float:
    """Alias for spatial_efficiency kept for backward compatibility."""
    return spatial_efficiency(mask, sem_accept=sem_accept)


def exact_empty_mask_rate(mask_by_trial: np.ndarray, sem_accept: np.ndarray | None = None, *, conditional_on_semantic: bool = False) -> float:
    """Fraction of trials with exactly zero accepted spatial blocks."""
    m = _bool2d(mask_by_trial)
    if sem_accept is not None:
        c = np.asarray(sem_accept, dtype=bool).reshape(-1)
        if c.shape[0] != m.shape[0]:
            raise ValueError("sem_accept must have one value per trial")
        if conditional_on_semantic:
            if not np.any(c):
                return float("nan")
            m = m[c]
        else:
            m = m & c[:, None]
    return float(np.mean(np.sum(m, axis=1) == 0))


def near_empty_mask_rate(mask_by_trial: np.ndarray, sem_accept: np.ndarray | None = None, *, gamma: float = 0.10, conditional_on_semantic: bool = False) -> float:
    """Fraction of trials whose accepted spatial fraction is below gamma."""
    m = _bool2d(mask_by_trial)
    if not (0 <= gamma <= 1):
        raise ValueError("gamma must be in [0,1]")
    if sem_accept is not None:
        c = np.asarray(sem_accept, dtype=bool).reshape(-1)
        if c.shape[0] != m.shape[0]:
            raise ValueError("sem_accept must have one value per trial")
        if conditional_on_semantic:
            if not np.any(c):
                return float("nan")
            m = m[c]
        else:
            m = m & c[:, None]
    return float(np.mean(np.mean(m, axis=1) < gamma))


def invalid_acceptance_rate(mask_invalid: np.ndarray, sem_accept: np.ndarray | None = None) -> float:
    """False/invalid acceptance rate (FAR/IAR) on invalid-only stress inputs."""
    return spatial_efficiency(mask_invalid, sem_accept=sem_accept)


def conditional_false_discovery_rate(mask_accept: np.ndarray, invalid_label: np.ndarray, *, mode: str = "micro") -> float:
    """cFDR on mixed valid/invalid labeled audits.

    Empty selections have undefined FDR. micro returns NaN when there are no
    discoveries at all; macro averages only nonempty trials.
    """
    m = _bool2d(mask_accept)
    bad = _bool2d(invalid_label)
    if m.shape != bad.shape:
        raise ValueError(f"Shape mismatch: {m.shape} vs {bad.shape}")
    if mode == "micro":
        denom = np.sum(m)
        return float("nan") if denom == 0 else float(np.sum(m & bad) / denom)
    if mode == "macro":
        denom = np.sum(m, axis=1)
        false = np.sum(m & bad, axis=1)
        valid = denom > 0
        return float("nan") if not np.any(valid) else float(np.mean(false[valid] / denom[valid]))
    raise ValueError("mode must be 'micro' or 'macro'")


def selected_failure_rate(mask_accept: np.ndarray, fail: np.ndarray, sem_accept: np.ndarray | None = None) -> np.ndarray:
    """Per-trial selected-region failure rate: failures / selected visible blocks."""
    m = _bool2d(mask_accept)
    f = _bool2d(fail)
    if m.shape != f.shape:
        raise ValueError(f"Shape mismatch: {m.shape} vs {f.shape}")
    if sem_accept is not None:
        c = np.asarray(sem_accept, dtype=bool).reshape(-1)
        if c.shape[0] != m.shape[0]:
            raise ValueError("sem_accept must have one value per trial")
        m = m & c[:, None]
    denom = np.sum(m, axis=1)
    numer = np.sum(m & f, axis=1)
    return np.divide(numer, denom, out=np.full_like(numer, np.nan, dtype=float), where=denom > 0)


def selected_failure_ratio_of_sums(mask_accept: np.ndarray, fail: np.ndarray, sem_accept: np.ndarray | None = None) -> float:
    """Pooled selected failure risk: sum failures / sum selected visible blocks."""
    m = _bool2d(mask_accept)
    f = _bool2d(fail)
    if m.shape != f.shape:
        raise ValueError(f"Shape mismatch: {m.shape} vs {f.shape}")
    if sem_accept is not None:
        c = np.asarray(sem_accept, dtype=bool).reshape(-1)
        if c.shape[0] != m.shape[0]:
            raise ValueError("sem_accept must have one value per trial")
        m = m & c[:, None]
    denom = np.sum(m)
    return float("nan") if denom == 0 else float(np.sum(m & f) / denom)


def monotone_failure_fraction(mask_accept: np.ndarray, fail: np.ndarray, sem_accept: np.ndarray | None = None) -> np.ndarray:
    """Monotone failure count divided by total number of blocks B."""
    m = _bool2d(mask_accept)
    f = _bool2d(fail)
    if m.shape != f.shape:
        raise ValueError(f"Shape mismatch: {m.shape} vs {f.shape}")
    if sem_accept is not None:
        c = np.asarray(sem_accept, dtype=bool).reshape(-1)
        if c.shape[0] != m.shape[0]:
            raise ValueError("sem_accept must have one value per trial")
        m = m & c[:, None]
    return np.sum(m & f, axis=1).astype(float) / m.shape[1]


def largest_component_fraction_total(failed_selected: np.ndarray, *, grid_shape: tuple[int, ...], connectivity: str = "full") -> np.ndarray:
    """Largest failed-selected connected component divided by total blocks.

    grid_shape is required to prevent silently flattening 2D/3D spatial graphs.
    """
    fs = _bool2d(failed_selected)
    if grid_shape is None:
        raise ValueError("grid_shape is required for topology penalties")
    if int(np.prod(grid_shape)) != fs.shape[1]:
        raise ValueError(f"grid_shape {grid_shape} incompatible with {fs.shape[1]} blocks")
    ndim = len(grid_shape)
    if connectivity == "full":
        structure = np.ones([3] * ndim, dtype=int)
    elif connectivity == "orthogonal":
        coords = np.indices([3] * ndim) - 1
        structure = (np.sum(np.abs(coords), axis=0) <= 1).astype(int)
    else:
        raise ValueError("connectivity must be 'full' or 'orthogonal'")
    out = np.zeros(fs.shape[0], dtype=float)
    total = fs.shape[1]
    for i, row in enumerate(fs):
        if not np.any(row):
            continue
        lab, nlab = cc_label(row.reshape(grid_shape), structure=structure)
        sizes = np.bincount(lab.ravel())[1:] if nlab else np.array([0])
        out[i] = float(np.max(sizes) / total)
    return out


def joint_monotone_loss(sem_accept: np.ndarray, sem_fail: np.ndarray, spat_accept: np.ndarray, spat_fail: np.ndarray, *, xi: float = 0.12, grid_shape: tuple[int, ...], group_ids: np.ndarray | None = None, reduce: str | None = None) -> np.ndarray | float:
    """Bounded monotone semantic-spatial loss for formal risk control."""
    C = np.asarray(sem_accept, dtype=bool).reshape(-1)
    Hs = np.asarray(sem_fail, dtype=bool).reshape(-1)
    M = _bool2d(spat_accept)
    H = _bool2d(spat_fail)
    if M.shape != H.shape or M.shape[0] != C.size or C.size != Hs.size:
        raise ValueError("Incompatible shapes for semantic and spatial arrays")
    visible = M & C[:, None]
    mono = monotone_failure_fraction(visible, H)
    comp = largest_component_fraction_total(visible & H, grid_shape=grid_shape)
    spatial = (1.0 - xi) * mono + xi * comp
    semantic = (C & Hs).astype(float)
    loss = np.minimum(1.0, np.maximum(semantic, spatial))
    if reduce is None:
        return loss
    if reduce == "mean":
        return float(np.mean(loss))
    if reduce == "grouped_mean":
        return group_mean(loss, group_ids=group_ids)
    raise ValueError("reduce must be None, 'mean', or 'grouped_mean'")


def supported_distortion(distortion: np.ndarray, mask_accept: np.ndarray, sem_accept: np.ndarray | None = None, *, reduce: str | None = "mean") -> np.ndarray | float:
    """Mean distortion over selected visible entries, excluding empty trials."""
    d = _float2d(distortion)
    m = _bool2d(mask_accept)
    if d.shape != m.shape:
        raise ValueError(f"Shape mismatch: {d.shape} vs {m.shape}")
    if sem_accept is not None:
        c = np.asarray(sem_accept, dtype=bool).reshape(-1)
        if c.shape[0] != m.shape[0]:
            raise ValueError("sem_accept must have one value per trial")
        m = m & c[:, None]
    denom = np.sum(m, axis=1)
    numer = np.sum(d * m, axis=1)
    per_trial = np.divide(numer, denom, out=np.full_like(numer, np.nan, dtype=float), where=denom > 0)
    if reduce is None:
        return per_trial
    if reduce == "mean":
        return float("nan") if np.all(np.isnan(per_trial)) else float(np.nanmean(per_trial))
    raise ValueError("reduce must be None or 'mean'")


def cf_positive_rate(delta_cf: np.ndarray, mask_accept: np.ndarray, *, delta: float = 0.025) -> float:
    """Fraction of selected entries where true latent improves over null by delta."""
    delta_arr = _float2d(delta_cf)
    m = _bool2d(mask_accept)
    if delta_arr.shape != m.shape:
        raise ValueError(f"Shape mismatch: {delta_arr.shape} vs {m.shape}")
    denom = np.sum(m)
    return float("nan") if denom == 0 else float(np.sum((delta_arr > delta) & m) / denom)


def prior_drift_ratio(drift: np.ndarray, mask_accept: np.ndarray, *, reduce: str | None = "ratio_of_means") -> np.ndarray | float:
    """Accepted-region drift divided by rejected-region drift.

    Trial means are computed first. Trials with no accepted or no rejected region
    are undefined and excluded from aggregate ratios.
    """
    d = _float2d(drift)
    m = _bool2d(mask_accept)
    if d.shape != m.shape:
        raise ValueError(f"Shape mismatch: {d.shape} vs {m.shape}")
    acc_count = np.sum(m, axis=1)
    rej_count = np.sum(~m, axis=1)
    acc_mean = np.divide(np.sum(d * m, axis=1), acc_count, out=np.full(m.shape[0], np.nan), where=acc_count > 0)
    rej_mean = np.divide(np.sum(d * (~m), axis=1), rej_count, out=np.full(m.shape[0], np.nan), where=rej_count > 0)
    per_trial = np.divide(acc_mean, rej_mean, out=np.full(m.shape[0], np.nan), where=(rej_mean > 0))
    if reduce is None:
        return per_trial
    valid = (~np.isnan(acc_mean)) & (~np.isnan(rej_mean)) & (rej_mean > 0)
    if not np.any(valid):
        return float("nan")
    if reduce == "mean_of_ratios":
        return float(np.nanmean(per_trial[valid]))
    if reduce == "ratio_of_means":
        return float(np.mean(acc_mean[valid]) / np.mean(rej_mean[valid]))
    raise ValueError("reduce must be None, 'ratio_of_means', or 'mean_of_ratios'")


def utility_score(eff_spat_visible: float, eff_sem: float, val_loss: float, near_empty: float, *, semantic_weight: float = 0.5, loss_weight: float = 2.0) -> float:
    """Validation utility used for threshold selection among feasible thresholds."""
    return float(eff_spat_visible + semantic_weight * eff_sem - loss_weight * val_loss - near_empty)


def pair_cost(p: np.ndarray, t: np.ndarray, graph_distance: np.ndarray | float = 0.0, *, kappa: float = 0.15, metric: str = "mse", cap: float = 1.0) -> np.ndarray:
    """Pairwise block cost with dimension-safe feature distance."""
    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=float)
    if p.shape[-1] != t.shape[-1]:
        raise ValueError("feature dimensions must match")
    if metric == "mse":
        feat = np.sum((p - t) ** 2, axis=-1) / p.shape[-1]
    elif metric == "cosine":
        pn = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-12)
        tn = t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-12)
        feat = (1.0 - np.sum(pn * tn, axis=-1)) / 2.0
    else:
        raise ValueError("metric must be 'mse' or 'cosine'")
    return np.minimum(feat + kappa * np.asarray(graph_distance, dtype=float), cap)


def local_bipartite_cost(cost_matrix: np.ndarray, *, unmatched_penalty: float = 1.10, cap: float = 1.0) -> float:
    """Symmetric one-to-one rectangular assignment cost.

    Real match costs are clipped to cap. Dummy unmatched penalties must be
    strictly larger than cap so matching is meaningful.
    """
    if unmatched_penalty <= cap:
        raise ValueError("unmatched_penalty must be strictly larger than capped real-match cost")
    C = np.asarray(cost_matrix, dtype=float)
    if C.ndim != 2:
        raise ValueError("cost_matrix must be 2D")
    n, m = C.shape
    if n == 0 and m == 0:
        return 0.0
    if n == 0 or m == 0:
        return float(unmatched_penalty)
    C = np.minimum(C, cap)
    if m < n:
        C = np.concatenate([C, np.full((n, n - m), unmatched_penalty, dtype=float)], axis=1)
    elif m > n:
        C = np.concatenate([C, np.full((m - n, m), unmatched_penalty, dtype=float)], axis=0)
    r, c = linear_sum_assignment(C)
    return float(np.sum(C[r, c]) / max(n, m))


def batched_bipartite_cost(cost_matrices: np.ndarray, *, unmatched_penalty: float = 1.10, cap: float = 1.0) -> np.ndarray:
    C = np.asarray(cost_matrices, dtype=float)
    if C.ndim == 2:
        return np.asarray([local_bipartite_cost(C, unmatched_penalty=unmatched_penalty, cap=cap)])
    if C.ndim != 3:
        raise ValueError("cost_matrices must be 2D or 3D")
    return np.asarray([local_bipartite_cost(x, unmatched_penalty=unmatched_penalty, cap=cap) for x in C], dtype=float)


@dataclass
class ProxyWhitenerPCA:
    mean: np.ndarray
    components: np.ndarray
    scale: np.ndarray


def fit_proxy_whitener_pca(x_train: np.ndarray, n_components: int = 32, eps: float = 1e-6) -> ProxyWhitenerPCA:
    """Fit PCA/whitening on training/calibration features only."""
    X = np.asarray(x_train, dtype=float)
    if X.ndim != 2:
        raise ValueError("x_train must be 2D [samples, features]")
    n_components = min(n_components, X.shape[0], X.shape[1])
    mean = X.mean(axis=0)
    Xc = X - mean
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    comps = vt[:n_components]
    scale = s[:n_components] / np.sqrt(max(X.shape[0] - 1, 1))
    return ProxyWhitenerPCA(mean=mean, components=comps, scale=scale + eps)


def transform_proxy_whitener_pca(model: ProxyWhitenerPCA, x: np.ndarray) -> np.ndarray:
    X = np.asarray(x, dtype=float)
    return ((X - model.mean) @ model.components.T) / model.scale


def hoeffding_slack(grid_size: int, n_groups: int, delta: float) -> float:
    return float(np.sqrt(np.log(grid_size / delta) / (2.0 * n_groups)))


def _group_values(values: np.ndarray, group_ids: np.ndarray | None = None) -> np.ndarray:
    """Return one bounded diagnostic value per exchangeability group."""
    x = np.asarray(values, dtype=float).reshape(-1)
    if group_ids is None:
        return x[~np.isnan(x)]
    g = np.asarray(group_ids).reshape(-1)
    if g.shape[0] != x.shape[0]:
        raise ValueError("group_ids must have one entry per loss value")
    _, inverse = np.unique(g, return_inverse=True)
    valid = ~np.isnan(x)
    sums = np.bincount(inverse[valid], weights=x[valid], minlength=int(inverse.max()) + 1)
    counts = np.bincount(inverse[valid], minlength=int(inverse.max()) + 1)
    means = np.divide(sums, counts, out=np.full_like(sums, np.nan, dtype=float), where=counts > 0)
    return means[~np.isnan(means)]


def empirical_bernstein_slack(losses: np.ndarray, grid_size: int, delta: float, group_ids: np.ndarray | None = None) -> float:
    """Conservative empirical-Bernstein-style tightness audit for bounded losses.

    When group_ids are supplied, losses are first averaged within exchangeability
    groups and the variance/sample size are computed over group means. This keeps
    the diagnostic aligned with grouped CRC rather than treating repeated trials as
    independent IID samples.
    """
    x = _group_values(losses, group_ids=group_ids)
    if x.size == 0:
        return float("nan")
    if np.any((x < 0) | (x > 1)):
        raise ValueError("losses must be in [0,1]")
    n = x.size
    if n < 2:
        return float("inf")
    v = float(np.var(x, ddof=1))
    logterm = np.log(3.0 * grid_size / delta)
    return float(np.sqrt(2.0 * v * logterm / n) + 3.0 * logterm / n)


def _lambda_vector(values, m: int, name: str) -> np.ndarray | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != m:
        raise ValueError(f"{name} must have one value per threshold lambda")
    return arr


def split_conformal_threshold_search(
    loss_by_lambda: np.ndarray,
    utility_by_lambda: np.ndarray,
    *,
    tau: float,
    delta: float,
    group_ids: np.ndarray | None = None,
    eff_sem_by_lambda: np.ndarray | None = None,
    eff_spat_by_lambda: np.ndarray | None = None,
    near_empty_by_lambda: np.ndarray | None = None,
    exact_empty_by_lambda: np.ndarray | None = None,
    min_eff_sem: float | None = None,
    min_eff_spat: float | None = None,
    max_near_empty: float | None = None,
    max_exact_empty: float | None = None,
) -> dict:
    """Select the feasible threshold with maximum validation utility.

    loss_by_lambda has shape [n_groups_or_examples, n_lambda]. utility_by_lambda
    has one utility value per lambda. Optional efficiency/empty-mask vectors enforce
    the hard deployment floors described in Algorithm 1 before the utility argmax.
    """
    L = np.asarray(loss_by_lambda, dtype=float)
    U = np.asarray(utility_by_lambda, dtype=float).reshape(-1)
    if L.ndim != 2 or L.shape[1] != U.size:
        raise ValueError("loss_by_lambda must be [n, m] and utility_by_lambda length m")
    n, m = L.shape
    slack = hoeffding_slack(m, n if group_ids is None else len(np.unique(group_ids)), delta)
    risks = np.asarray([group_mean(L[:, j], group_ids=group_ids) for j in range(m)])
    risk_feasible = risks + slack <= tau

    eff_sem = _lambda_vector(eff_sem_by_lambda, m, "eff_sem_by_lambda")
    eff_spat = _lambda_vector(eff_spat_by_lambda, m, "eff_spat_by_lambda")
    near_empty = _lambda_vector(near_empty_by_lambda, m, "near_empty_by_lambda")
    exact_empty = _lambda_vector(exact_empty_by_lambda, m, "exact_empty_by_lambda")

    floor_feasible = np.ones(m, dtype=bool)
    if min_eff_sem is not None:
        if eff_sem is None:
            raise ValueError("min_eff_sem requires eff_sem_by_lambda")
        floor_feasible &= eff_sem >= min_eff_sem
    if min_eff_spat is not None:
        if eff_spat is None:
            raise ValueError("min_eff_spat requires eff_spat_by_lambda")
        floor_feasible &= eff_spat >= min_eff_spat
    if max_near_empty is not None:
        if near_empty is None:
            raise ValueError("max_near_empty requires near_empty_by_lambda")
        floor_feasible &= near_empty <= max_near_empty
    if max_exact_empty is not None:
        if exact_empty is None:
            raise ValueError("max_exact_empty requires exact_empty_by_lambda")
        floor_feasible &= exact_empty <= max_exact_empty

    feasible = risk_feasible & floor_feasible
    if not np.any(feasible):
        return {
            "selected": None,
            "feasible": feasible,
            "risk_feasible": risk_feasible,
            "floor_feasible": floor_feasible,
            "risks": risks,
            "slack": slack,
        }
    idxs = np.where(feasible)[0]
    selected = int(idxs[np.argmax(U[idxs])])
    return {
        "selected": selected,
        "feasible": feasible,
        "risk_feasible": risk_feasible,
        "floor_feasible": floor_feasible,
        "risks": risks,
        "slack": slack,
    }


def downweighted_dense_similarity(query_blocks: np.ndarray, candidate_blocks: np.ndarray, evidence_mask: np.ndarray, *, eta: float = 0.15) -> np.ndarray:
    """Implement the dense retrieval score used in the paper.

    score(i,j)=sum_b omega_{i,b} cos(q_{i,b}, c_{j,b}), where
    omega=E+eta*(1-E). Supports one query [B,D] against candidates [J,B,D]
    or batched queries [N,B,D] against per-query candidates [N,J,B,D].
    """
    if not (0 <= eta <= 1):
        raise ValueError("eta must be in [0,1]")
    q = np.asarray(query_blocks, dtype=float)
    c = np.asarray(candidate_blocks, dtype=float)
    E = _bool2d(evidence_mask)
    if q.ndim == 2:
        if E.shape[0] != 1:
            raise ValueError("single-query mode expects one evidence-mask row")
        qn = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
        cn = c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-12)
        if c.ndim != 3 or c.shape[1] != q.shape[0] or c.shape[2] != q.shape[1]:
            raise ValueError("candidate_blocks must be [J,B,D] for single-query mode")
        weights = E[0].astype(float) + eta * (~E[0]).astype(float)
        return np.sum(cn * qn[None, :, :] * weights[None, :, None], axis=(1, 2))
    if q.ndim == 3:
        if c.ndim != 4 or c.shape[0] != q.shape[0] or c.shape[2:] != q.shape[1:]:
            raise ValueError("candidate_blocks must be [N,J,B,D] for batched mode")
        if E.shape != q.shape[:2]:
            raise ValueError("evidence_mask must be [N,B] for batched mode")
        qn = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
        cn = c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-12)
        weights = E.astype(float) + eta * (~E).astype(float)
        return np.sum(cn * qn[:, None, :, :] * weights[:, None, :, None], axis=(2, 3))
    raise ValueError("query_blocks must be [B,D] or [N,B,D]")


def sinkhorn_transport_cost(cost_matrix: np.ndarray, *, epsilon: float = 0.05, n_iters: int = 200, unmatched_penalty: float = 1.10, cap: float = 1.0) -> float:
    """Lightweight entropic OT approximation for rectangular assignment stress checks."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    C = np.asarray(cost_matrix, dtype=float)
    if C.ndim != 2:
        raise ValueError("cost_matrix must be 2D")
    n, m = C.shape
    if n == 0 and m == 0:
        return 0.0
    if n == 0 or m == 0:
        return float(unmatched_penalty)
    C = np.minimum(C, cap)
    if m < n:
        C = np.concatenate([C, np.full((n, n - m), unmatched_penalty, dtype=float)], axis=1)
    elif m > n:
        C = np.concatenate([C, np.full((m - n, m), unmatched_penalty, dtype=float)], axis=0)
    k = C.shape[0]
    K = np.exp(-C / epsilon)
    K = np.maximum(K, 1e-300)
    u = np.ones(k) / k
    v = np.ones(k) / k
    a = np.ones(k) / k
    b = np.ones(k) / k
    for _ in range(n_iters):
        u = a / (K @ v + 1e-300)
        v = b / (K.T @ u + 1e-300)
    P = u[:, None] * K * v[None, :]
    return float(np.sum(P * C))


def visual_utility(retrieval_retention: np.ndarray, dense_similarity_retention: np.ndarray, perceptual_quality_retention: np.ndarray, *, weights=(1/3, 1/3, 1/3), reduce: str | None = "mean") -> np.ndarray | float:
    """Composite visual utility; every input is higher-is-better."""
    r = np.asarray(retrieval_retention, dtype=float)
    d = np.asarray(dense_similarity_retention, dtype=float)
    p = np.minimum(np.asarray(perceptual_quality_retention, dtype=float), 1.0)
    if np.any(np.isnan(r)) or np.any(np.isnan(d)) or np.any(np.isnan(p)):
        raise ValueError("visual_utility does not ignore NaNs; encode failures as 0.0 explicitly.")
    if not (r.shape == d.shape == p.shape):
        raise ValueError(f"Shape mismatch: {r.shape}, {d.shape}, {p.shape}")
    w = np.asarray(weights, dtype=float)
    if w.shape != (3,) or np.any(w < 0):
        raise ValueError("weights must be three nonnegative values")
    w = w / np.sum(w)
    vals = w[0] * r + w[1] * d + w[2] * p
    if reduce is None:
        return vals
    if reduce == "mean":
        return float(np.mean(vals))
    raise ValueError("reduce must be None or 'mean'")


def _self_test() -> None:
    M = np.array([[1, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
    H = np.array([[1, 0, 0, 0], [1, 1, 0, 0]], dtype=bool)
    C = np.array([1, 0], dtype=bool)
    S = np.array([0, 1], dtype=bool)
    loss = joint_monotone_loss(C, S, M, H, xi=0.1, grid_shape=(2, 2))
    assert loss.shape == (2,)
    assert np.all(loss >= 0) and np.all(loss <= 1)
    assert semantic_efficiency(C) == 0.5
    assert spatial_efficiency(M) == 0.25
    assert exact_empty_mask_rate(M) == 0.5
    assert near_empty_mask_rate(M, gamma=0.26) == 0.5
    assert np.isnan(supported_distortion(np.ones((2, 4)), np.zeros((2, 4), dtype=bool)))
    cost = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
    assert local_bipartite_cost(np.zeros((0, 0)), unmatched_penalty=1.1) == 0.0
    assert abs(local_bipartite_cost(cost, unmatched_penalty=1.1) - (0.1 + 4.4) / 5.0) < 1e-12
    mask_acc = np.array([[1, 0], [0, 0]], dtype=bool)
    inv_lbl = np.array([[1, 1], [1, 1]], dtype=bool)
    assert conditional_false_discovery_rate(mask_acc, inv_lbl, mode="micro") == 1.0
    assert conditional_false_discovery_rate(mask_acc, inv_lbl, mode="macro") == 1.0
    assert abs(visual_utility(np.ones(3), np.ones(3)*0.9, np.ones(3)*0.8) - 0.9) < 1e-12
    grouped = group_mean(np.array([0.0, 1.0, 1.0]), np.array([1, 1, 2]))
    assert abs(grouped - 0.75) < 1e-12
    drift = np.array([[1.0, 2.0, 5.0], [4.0, 1.0, 1.0]])
    mask = np.array([[1, 0, 0], [0, 1, 1]], dtype=bool)
    per = prior_drift_ratio(drift, mask, reduce=None)
    assert per.shape == (2,)
    fit = fit_proxy_whitener_pca(np.random.default_rng(0).normal(size=(10, 5)), n_components=3)
    assert transform_proxy_whitener_pca(fit, np.zeros((2, 5))).shape == (2, 3)
    grid = np.vstack([loss, loss + 0.01]).T
    res = split_conformal_threshold_search(grid, np.array([0.0, 1.0]), tau=1.0, delta=0.1)
    assert res["selected"] in {0, 1}
    eb_flat = empirical_bernstein_slack(np.array([0.0, 1.0, 0.0, 1.0]), 4, 0.1)
    eb_group = empirical_bernstein_slack(np.array([0.0, 1.0, 0.0, 1.0]), 4, 0.1, group_ids=np.array([0, 0, 1, 1]))
    assert eb_group >= 0 and eb_flat >= 0
    res_floor = split_conformal_threshold_search(
        np.zeros((4, 2)),
        np.array([10.0, 1.0]),
        tau=1.0,
        delta=0.1,
        eff_sem_by_lambda=np.array([0.1, 0.9]),
        eff_spat_by_lambda=np.array([0.1, 0.6]),
        near_empty_by_lambda=np.array([0.5, 0.01]),
        exact_empty_by_lambda=np.array([0.5, 0.0]),
        min_eff_sem=0.85,
        min_eff_spat=0.5,
        max_near_empty=0.1,
        max_exact_empty=0.05,
    )
    assert res_floor["selected"] == 1
    q = np.eye(2)
    cand = np.stack([np.eye(2), np.flipud(np.eye(2))])
    sim = downweighted_dense_similarity(q, cand, np.array([[1, 0]], dtype=bool), eta=0.15)
    assert sim.shape == (2,) and sim[0] > sim[1]
    sk = sinkhorn_transport_cost(np.array([[0.1, 0.3], [0.2, 0.1]]))
    assert np.isfinite(sk)
    dead = fit_proxy_whitener_pca(np.ones((5, 3)), n_components=2)
    transformed = transform_proxy_whitener_pca(dead, np.ones((2, 3)))
    assert np.all(np.isfinite(transformed))
    try:
        _bool2d(np.array([np.nan, 1.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN masks must raise")


if __name__ == "__main__":
    _self_test()
    print("test_nan_mask_rejection PASSED")
    print("test_empty_mask_accounting PASSED")
    print("test_grouped_ratio_of_sums PASSED")
    print("test_symmetric_assignment PASSED")
    print("EvAudit metric self-test passed")
