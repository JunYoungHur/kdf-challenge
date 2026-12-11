"""Scores for "how far is this file from the training data" (higher = farther).

Used by scripts/run_reject.py (docs/EVAL_PLAN_BOARD.md, section 5).  Inputs are the standardised
frozen features that the logistic regression of B1 sees.
"""
import numpy as np


class Mahalanobis:
    """Distance to the nearest class mean under one shared covariance.

    The covariance is the pooled within-class covariance S, shrunk towards a scaled identity:
    (1 - shrink) * S + shrink * mean(diag(S)) * I.  Classes: real speech and each training generator.
    """

    def __init__(self, shrink=0.1):
        self.shrink = shrink

    def fit(self, Z, labels):
        labels = np.asarray(labels)
        classes = sorted(set(labels))
        self.mu = np.stack([Z[labels == c].mean(0) for c in classes])
        R = np.concatenate([Z[labels == c] - Z[labels == c].mean(0) for c in classes])
        S = R.T @ R / len(R)
        S = (1 - self.shrink) * S + self.shrink * np.trace(S) / len(S) * np.eye(len(S))
        self.P = np.linalg.inv(S)
        return self

    def score(self, Z):
        d2 = np.stack([(((Z - m) @ self.P) * (Z - m)).sum(1) for m in self.mu])
        return np.sqrt(np.maximum(d2.min(0), 0.0))


class KNN:
    """Distance to the k-th nearest training file after scaling every feature vector to unit length."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, Z):
        self.T = (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)
        return self

    def score(self, Z, chunk=2048):
        Q = (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)
        out = []
        for i in range(0, len(Q), chunk):
            sim = Q[i: i + chunk] @ self.T.T
            kth = -np.partition(-sim, self.k - 1, axis=1)[:, self.k - 1]      # k-th largest cosine similarity
            out.append(np.sqrt(np.maximum(2 - 2 * kth.astype(np.float64), 0.0)))
        return np.concatenate(out)
