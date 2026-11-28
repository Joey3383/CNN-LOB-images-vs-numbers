"""Numerically stable *alternative* forward-only targets for notebook 5.

The source FI-2010 labels are preserved in data/{train,val,test}.npz. These
alternative labels are NOT a correction of the source labels and must not be
presented as such. For the DecPre files, bid/ask prices lie on 1e-4 grid and
mid-prices on the half-tick (5e-5) grid. Summing changes in integer half-ticks
avoids cancellation error from subtracting two long floating-point cumsums.

The target is mean(mid[e+1:e+h+1] - mid[e]) / mid[e].
If the share of *exact* zero returns is already greater than the source
Stationary share, nonnegative thresholds cannot match that source share.
We retain those zero-return cases as Stationary instead of fabricating moves.
"""

import numpy as np

LABEL_VERSION = 'forward_matched_integer_half_ticks_v2'
HALF_TICK = 5e-5  # DecPre best bid/ask ticks are 1e-4


def to_half_ticks(mid_prices):
    values = np.asarray(mid_prices, dtype=np.float64)
    ticks = np.rint(values / HALF_TICK).astype(np.int64)
    if not np.all(np.isfinite(values)) or not np.allclose(values, ticks * HALF_TICK, rtol=0, atol=1e-10):
        raise ValueError('Mid-prices are not on the expected FI-2010 DecPre half-tick grid')
    if np.any(ticks <= 0):
        raise ValueError('Expected positive mid-prices')
    return ticks


def calculate_returns(indices, tick_prices, horizon_rows):
    """Exact integer tick differences, converted to returns only at the end."""
    result = np.empty(len(indices), dtype=np.float64)
    for filename in indices['file'].unique():
        mask = (indices['file'] == filename).to_numpy()
        end = indices.loc[mask, 'end_row'].to_numpy(dtype=np.int64)
        mid = tick_prices[filename]
        if np.any(end < 0) or np.any(end + horizon_rows >= len(mid)):
            raise ValueError(f'Future horizon exceeds file bounds: {filename}')
        # h <= 10 for the matched experiment; each difference is an exact integer.
        next_ticks = mid[end[:, None] + np.arange(1, horizon_rows + 1)]
        sum_tick_moves = (next_ticks - mid[end, None]).sum(axis=1, dtype=np.int64)
        result[mask] = sum_tick_moves / (horizon_rows * mid[end])
    return result


def build_labels(mid_by_file, indices_by_split, official_by_split, horizon_rows):
    """Returns, train-calibrated thresholds, 0=Up/1=Stationary/2=Down, diagnostics."""
    horizons = tuple(horizon_rows.keys())
    tick_prices = {f: to_half_ticks(m) for f, m in mid_by_file.items()}
    ret = {split: np.column_stack([calculate_returns(idx, tick_prices, horizon_rows[k])
                                   for k in horizons])
           for split, idx in indices_by_split.items()}
    labels = {s: np.empty_like(official_by_split[s], dtype=np.int8) for s in indices_by_split}
    alpha_list, summary = [], {}
    for j, k in enumerate(horizons):
        target_share = float(np.mean(official_by_split['train'][:, j] == 1))
        alpha = float(np.quantile(np.abs(ret['train'][:, j]), target_share))
        alpha = max(alpha, 0.0)
        alpha_list.append(alpha)
        for s in indices_by_split:
            r = ret[s][:, j]
            labels[s][:, j] = np.where(r > alpha, 0, np.where(r < -alpha, 2, 1))
            assert not np.any((r == 0) & (labels[s][:, j] != 1))
        zero_share = float(np.mean(ret['train'][:, j] == 0))
        actual_share = float(np.mean(labels['train'][:, j] == 1))
        summary[f'k{k}'] = {
            'future_rows': int(horizon_rows[k]),
            'alpha_train_only': alpha,
            'target_stationary_share_train': target_share,
            'exact_zero_return_share_train': zero_share,
            'achieved_stationary_share_train': actual_share,
            'exact_balance_achievable': bool(zero_share <= target_share),
            'class_proportions': {s: {c: round(float(np.mean(labels[s][:, j] == i)), 5)
                                     for i, c in enumerate(('Up', 'Stationary', 'Down'))}
                                  for s in indices_by_split},
        }
    return ret, np.asarray(alpha_list), labels, summary
