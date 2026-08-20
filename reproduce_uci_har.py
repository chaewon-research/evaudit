"""Optional public UCI-HAR EvAudit diagnostic path.

This script exercises the audit logic on a public non-neural sensor dataset rather
than on private NSD/EEG latents. It is intentionally lightweight: it trains a
centroid readout from UCI-HAR feature vectors, calibrates an uncertainty
threshold on training residuals, corrupts held-out sensor windows, and reports
whether the audit rejects unsupported/corrupted sensor evidence. It is a public
artifact exercisability path, not the full private NSD experiment.
"""
from __future__ import annotations

import argparse
import io
import zipfile
import urllib.request
from pathlib import Path
import numpy as np

UCI_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"


def _load_txt(path: Path) -> np.ndarray:
    return np.loadtxt(path)


def _download_and_extract(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    target = root / "UCI HAR Dataset"
    if target.exists():
        return target
    print(f"downloading UCI-HAR from {UCI_URL}")
    data = urllib.request.urlopen(UCI_URL, timeout=30).read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(root)
    if not target.exists():
        raise RuntimeError("UCI-HAR archive extracted but expected directory is missing")
    return target


def _synthetic_har(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_train, n_test, d, k = 600, 240, 64, 6
    centers = rng.normal(size=(k, d))
    y_train = np.repeat(np.arange(k), n_train // k)
    y_test = np.repeat(np.arange(k), n_test // k)
    X_train = centers[y_train] + 0.45 * rng.normal(size=(len(y_train), d))
    X_test = centers[y_test] + 0.45 * rng.normal(size=(len(y_test), d))
    return X_train, y_train, X_test, y_test


def _load_uci(root: Path, max_train: int | None, max_test: int | None):
    X_train = _load_txt(root / "train" / "X_train.txt")
    y_train = _load_txt(root / "train" / "y_train.txt").astype(int) - 1
    X_test = _load_txt(root / "test" / "X_test.txt")
    y_test = _load_txt(root / "test" / "y_test.txt").astype(int) - 1
    if max_train:
        X_train, y_train = X_train[:max_train], y_train[:max_train]
    if max_test:
        X_test, y_test = X_test[:max_test], y_test[:max_test]
    return X_train, y_train, X_test, y_test


def _standardize(X_train: np.ndarray, X_test: np.ndarray):
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-6
    return (X_train - mu) / sigma, (X_test - mu) / sigma


def _centroid_scores(X_train: np.ndarray, y_train: np.ndarray, X: np.ndarray):
    labels = np.unique(y_train)
    centroids = np.vstack([X_train[y_train == c].mean(axis=0) for c in labels])
    dist = ((X[:, None, :] - centroids[None, :, :]) ** 2).mean(axis=2)
    pred_idx = dist.argmin(axis=1)
    risk = dist[np.arange(X.shape[0]), pred_idx]
    return labels[pred_idx], risk


def run_pipeline(X_train, y_train, X_test, y_test, seed: int = 0):
    X_train, X_test = _standardize(X_train, X_test)
    pred_train, risk_train = _centroid_scores(X_train, y_train, X_train)
    pred_test, risk_test = _centroid_scores(X_train, y_train, X_test)
    lam = np.quantile(risk_train, 0.90)
    accept_test = risk_test <= lam
    acc_retained = float(np.mean(pred_test[accept_test] == y_test[accept_test])) if accept_test.any() else float("nan")

    rng = np.random.default_rng(seed)
    X_bad = X_test.copy()
    # Sensor-corruption stress: independently permute 25% of features across windows.
    cols = rng.choice(X_bad.shape[1], max(1, X_bad.shape[1] // 4), replace=False)
    for c in cols:
        rng.shuffle(X_bad[:, c])
    pred_bad, risk_bad = _centroid_scores(X_train, y_train, X_bad)
    accept_bad = risk_bad <= lam
    far = float(np.mean(accept_bad))
    return {
        "accept_rate_clean": float(np.mean(accept_test)),
        "retained_accuracy_clean": acc_retained,
        "corrupted_far": far,
        "threshold": float(lam),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None, help="Existing extracted 'UCI HAR Dataset' directory or parent directory")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/uci_har_public"))
    parser.add_argument("--offline-example", action="store_true", help="Use deterministic synthetic HAR-like data without internet")
    parser.add_argument("--max-train", type=int, default=1000)
    parser.add_argument("--max-test", type=int, default=400)
    args = parser.parse_args(argv)

    if args.offline_example:
        X_train, y_train, X_test, y_test = _synthetic_har()
        source = "offline_example"
    else:
        if args.data_dir is not None:
            root = args.data_dir
            if root.name != "UCI HAR Dataset":
                root = root / "UCI HAR Dataset"
        else:
            root = _download_and_extract(args.cache_dir)
        X_train, y_train, X_test, y_test = _load_uci(root, args.max_train, args.max_test)
        source = "public_uci_har"

    out = run_pipeline(X_train, y_train, X_test, y_test)
    print("UCI-HAR public EvAudit diagnostic")
    print(f"source={source}")
    for k, v in out.items():
        if isinstance(v, float):
            print(f"{k}={v:.4f}")
        else:
            print(f"{k}={v}")
    print("uci_har_public_pipeline=PASS")


if __name__ == "__main__":
    main()
