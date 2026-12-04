"""Evaluation metrics for the vegetation index forecasting dataset.

All values are in raw VI units (not normalized). Metrics are computed per split and per VI, pooled over all
items, where an item is one (window, step) pair.

Usage, for one split and one VI k (0 = NDVI, 1 = GNDVI, 2 = EVI):

    naive = last_observation(d["history"], d["history_mask"], feature_names)   # (N, 3), one row per window
    m = metrics(pred[:, :, k, :], target[:, :, k], naive[:, k], quantiles=[0.1, 0.5, 0.9])

pred has shape (N windows, 3 steps, 3 VIs, Q quantiles in ascending order); Q = 1 for a point forecast.
target has shape (N, 3 steps, 3 VIs), with NaN where target_mask is True.
"""
import math

import numpy as np

VIS = ["NDVI", "GNDVI", "EVI"]
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy < 2.0 has only np.trapz
TARGET_NAMES = [f"avg_{v}_clear_sky" for v in VIS]


def last_observation(histories, history_masks, feature_names):
    """Persistence (naive) forecast: last valid historical value of each VI, for every window.

    histories, history_masks: the `history` and `history_mask` arrays of an .npz file (one element per window).
    feature_names: `feature_names` from the matching .json file.
    Returns (N, 3) in the order NDVI, GNDVI, EVI; NaN if a window has no valid value.
    """
    cols = [feature_names.index(f"target_history_{t}") for t in TARGET_NAMES]
    out = np.full((len(histories), len(cols)), np.nan, dtype=np.float32)
    for i in range(len(histories)):
        hist = np.asarray(histories[i], dtype=np.float32)[:, cols]
        hmask = np.asarray(history_masks[i], dtype=bool)[:, cols]
        for k in range(len(cols)):
            valid = ~hmask[:, k] & np.isfinite(hist[:, k])
            if valid.any():
                out[i, k] = hist[valid, k][-1]
    return out


def _std(values):
    return float(np.std(values)) if values.size > 1 else float("nan")


def metrics(pred, target, naive, quantiles, threshold=1.0):
    """Metrics of one VI on one split.

    pred: (N, steps, Q) predicted quantiles, ascending (Q = 1: point forecast); must contain q = 0.5 if Q > 1.
    target: (N, steps) true values, NaN = missing.
    naive: (N,) last observed value of the same VI (see last_observation); used for every step.
    quantiles: list of the Q quantile levels.
    threshold: items with |target| > threshold are excluded.

    Point metrics (MSE, RMSE, MAE, WMAPE, MASE) use the median (q = 0.5) or the point forecast.
    MASE = MAE of the model / MAE of the persistence forecast on the same items.
    pinball_loss = mean over items of the MEAN over quantiles of the pinball loss.
    crps = mean over items of 2 * trapezoidal integral of the pinball loss over the given quantile levels.
    "*_std" = population standard deviation over items.
    """
    quantiles = [float(q) for q in quantiles]
    valid = np.isfinite(target)
    if threshold is not None:
        valid &= np.abs(target) <= threshold
    n = int(valid.sum())
    y = target[valid].astype(np.float64)
    p = pred[valid].astype(np.float64)  # (n, Q)
    if not np.isfinite(p).all():
        raise ValueError("non-finite predictions on valid items")
    if len(quantiles) == 1:
        med = p[:, 0]
    else:
        if 0.5 not in quantiles:
            raise ValueError("median quantile 0.5 required")
        med = p[:, quantiles.index(0.5)]
    out = {"n_items": n, "n_windows": int(target.shape[0])}

    err = med - y
    sq, ab = err ** 2, np.abs(err)
    mse = float(sq.mean())
    rmse = math.sqrt(mse)
    mse_std = _std(sq)
    mae = float(ab.mean())
    mae_std = _std(ab)
    abs_y = float(np.abs(y).sum())
    out.update({
        "mse": mse, "mse_std": mse_std,
        "rmse": rmse, "rmse_std": 0.5 * mse_std / rmse if rmse > 0 and not math.isnan(mse_std) else float("nan"),
        "mae": mae, "mae_std": mae_std,
        "wmape": float(ab.sum()) / abs_y if abs_y > 0 else float("nan"),
        "wmape_std": mae_std * n / abs_y if abs_y > 0 and not math.isnan(mae_std) else float("nan"),
    })

    naive_items = np.broadcast_to(naive[:, None], target.shape)[valid].astype(np.float64)
    has_naive = np.isfinite(naive_items)
    naive_err = np.abs(y[has_naive] - naive_items[has_naive])
    if naive_err.size > 0 and naive_err.sum() > 0:
        den = float(naive_err.mean())
        out["naive_mae"] = den
        out["mase"] = mae / den
        out["mase_std"] = mae_std / den if not math.isnan(mae_std) else float("nan")
    else:
        out["naive_mae"] = out["mase"] = out["mase_std"] = float("nan")

    if len(quantiles) > 1:
        d = y[:, None] - p
        q = np.asarray(quantiles)[None, :]
        rho = np.abs(d) * (q * (d >= 0) + (1 - q) * (d < 0))
        pin = rho.mean(axis=1)
        crps = 2 * _trapezoid(rho, quantiles, axis=1)
        lo, hi = p[:, 0], p[:, -1]
        out.update({
            "pinball_loss": float(pin.mean()), "pinball_loss_std": _std(pin),
            "crps": float(crps.mean()), "crps_std": _std(crps),
            "coverage": float(((y >= lo) & (y <= hi)).mean()),
            "interval_width": float((hi - lo).mean()),
            "crossing_rate": float(np.any(p[:, :-1] > p[:, 1:], axis=1).mean()),
        })
        for k, tau in enumerate(quantiles):
            out[f"pinball_q{tau:.2f}"] = float(rho[:, k].mean())
            out[f"pinball_q{tau:.2f}_std"] = _std(rho[:, k])
    return out
