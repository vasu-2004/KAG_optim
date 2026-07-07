"""
ingestion.kmeans — Lightweight KMeans clustering (no scikit-learn)
==================================================================
Drop-in replacement for sklearn.cluster.KMeans used in the denoising
pipeline.  Uses only NumPy so the docker image avoids the heavy
scikit-learn install and its transitive deps (scipy, joblib, …).
"""
from __future__ import annotations

import numpy as np
from typing import Optional


class KMeans:
    """Minimal KMeans compatible with the sklearn API surface used in pipeline.py.

    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    random_state : int or None
        Seed for reproducibility.
    n_init : int
        Number of independent initialisations (best inertia wins).
    max_iter : int
        Maximum iterations per run.
    tol : float
        Convergence tolerance on centroid movement.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        random_state: Optional[int] = None,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
    ):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        # Populated after fit
        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = float("inf")

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "KMeans":
        """Fit the model to data *X* (n_samples, n_features)."""
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        k = min(self.n_clusters, n_samples)

        rng = np.random.RandomState(self.random_state)

        best_centers = None
        best_labels = None
        best_inertia = float("inf")

        for _ in range(self.n_init):
            centers = self._init_centers(X, k, rng)
            labels = np.empty(n_samples, dtype=np.intp)

            for _ in range(self.max_iter):
                # Assign each point to the nearest center
                dists = self._pairwise_distances(X, centers)
                np.argmin(dists, axis=1, out=labels)

                # Recompute centers
                new_centers = np.empty_like(centers)
                for c in range(k):
                    members = X[labels == c]
                    if len(members) == 0:
                        # Re-seed empty cluster from a random point
                        new_centers[c] = X[rng.randint(n_samples)]
                    else:
                        new_centers[c] = members.mean(axis=0)

                shift = np.sum((new_centers - centers) ** 2)
                centers = new_centers
                if shift <= self.tol:
                    break

            inertia = self._compute_inertia(X, centers, labels)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.copy()
                best_labels = labels.copy()

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels for new data."""
        X = np.asarray(X, dtype=np.float64)
        dists = self._pairwise_distances(X, self.cluster_centers_)
        return np.argmin(dists, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return labels in one call."""
        self.fit(X)
        return self.labels_

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _init_centers(X: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
        """KMeans++ initialisation."""
        n_samples = X.shape[0]
        centers = np.empty((k, X.shape[1]), dtype=np.float64)
        idx = rng.randint(n_samples)
        centers[0] = X[idx]

        for c in range(1, k):
            dists = np.sum((X[:, None, :] - centers[None, :c, :]) ** 2, axis=2)
            min_dists = dists.min(axis=1)
            total = min_dists.sum()
            if total == 0:
                centers[c] = X[rng.randint(n_samples)]
            else:
                probs = min_dists / total
                idx = rng.choice(n_samples, p=probs)
                centers[c] = X[idx]

        return centers

    @staticmethod
    def _pairwise_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """Squared Euclidean distances  (n_samples, k)."""
        # ||x - c||² = ||x||² - 2 x·c + ||c||²
        XX = np.sum(X ** 2, axis=1, keepdims=True)          # (n, 1)
        CC = np.sum(centers ** 2, axis=1, keepdims=True).T   # (1, k)
        XC = X @ centers.T                                    # (n, k)
        return np.maximum(XX - 2 * XC + CC, 0.0)

    @staticmethod
    def _compute_inertia(X: np.ndarray, centers: np.ndarray, labels: np.ndarray) -> float:
        """Sum of squared distances of each point to its cluster centre."""
        return float(np.sum((X - centers[labels]) ** 2))
