"""Metrics for KDF v2.  Scores: higher = more likely GENERATED."""
import numpy as np


def eer(y, s):
    """(EER, threshold).  y: 1 = generated (positive), 0 = human."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    ths = np.unique(s)
    far = np.array([(s[~y] >= t).mean() for t in ths])   # human flagged as generated
    frr = np.array([(s[y] < t).mean() for t in ths])     # generated accepted as human
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(ths[i])


def auroc(y, s):
    """Probability that a positive scores above a negative (ties count 1/2)."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i: j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def speaker_bootstrap(speakers, stat, n_boot=2000, seed=2026):
    """95 % percentile interval of `stat(idx)` when SPEAKERS are resampled with replacement.
    All rows of a drawn speaker come along, so pairing across cells is preserved."""
    speakers = np.asarray(speakers)
    uniq = np.unique(speakers)
    rows = {u: np.where(speakers == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        v = stat(idx)
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
