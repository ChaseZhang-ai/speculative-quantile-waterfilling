"""NumPy-only diagnostic copied from the authenticated archive runner."""
import numpy as np


def waterfill_quantile_1d(p_mat: np.ndarray) -> np.ndarray:
    """Exact empirical quantile water-filling over rows [N, K] -> q in Delta^{K-1}."""
    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        q = np.quantile(p_mat, 1.0 - mid, axis=0)
        if q.sum() > 1.0:
            lo = mid
        else:
            hi = mid
    q = np.quantile(p_mat, 1.0 - hi, axis=0)
    s = float(q.sum())
    if s > 0:
        q = q / s
    else:
        q = np.zeros(p_mat.shape[1], dtype=np.float64)
        q[0] = 1.0
    return q.astype(np.float32)
