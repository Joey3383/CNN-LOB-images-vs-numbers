"""Forward-only labels for the exported FI-2010 samples (robustness check).

The original FI-2010 labels compare the mean of the next k mid-prices with the mean of the previous k mid-prices,
so part of each label is already visible at the end of the input window. Here the label uses ONLY the future:

    r_k(e) = mean(mid[e+1 .. e+k]) / mid[e] - 1        (mid = (best ask + best bid) / 2, e = endpoint row)
    Up if r > alpha_k, Down if r < -alpha_k, otherwise Stationary

alpha_k is chosen on the TRAINING split only, so that the share of Stationary in training equals the share of
Stationary in the original FI-2010 training labels for the same horizon (same class balance, comparable macro-F1).
The future rows e+1 .. e+k always lie inside the same stock/day segment (exporter keeps a 100-row guard).

Usage: python forward_labels.py <folder with FI-2010 DecPre txt files> <data folder>   -> <data>/labels_forward.npz
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fi2010_images import HORIZONS, load_fi2010_txt  # noqa: E402


def future_returns(X, end_rows, k):
    mid = (X[:, 0] + X[:, 2]) / 2
    c = np.concatenate([[0.0], np.cumsum(mid)])
    e = np.asarray(end_rows)
    fut = (c[e + k + 1] - c[e + 1]) / k                   # mean of mid[e+1 .. e+k]
    return fut / mid[e] - 1


def main(raw_dir, data_dir):
    raw_dir, data_dir = Path(raw_dir), Path(data_dir)
    idx = {s: list(csv.DictReader(open(data_dir / f'{s}_index.csv'))) for s in ('train', 'val', 'test')}
    segs = list(csv.DictReader(open(data_dir / 'segments_verified.csv')))
    files = sorted({r['file'] for rows in idx.values() for r in rows})
    arrays = {f: load_fi2010_txt(raw_dir / f)[0] for f in files}
    orig = {s: np.load(data_dir / f'{s}.npz')['labels'] for s in idx}

    # future guard check: every e + 100 stays inside its segment
    seg_of = {(s['file'], int(s['stock']), int(s['day'])): (int(s['start']), int(s['stop'])) for s in segs}
    for s, rows in idx.items():
        for r in rows:
            start, stop = seg_of[(r['file'], int(r['stock']), int(r['day']))]
            assert int(r['end_row']) + max(HORIZONS) < stop

    R = {}
    for s, rows in idx.items():
        out = np.zeros((len(rows), len(HORIZONS)))
        by_file = {}
        for i, r in enumerate(rows):
            by_file.setdefault(r['file'], []).append((i, int(r['end_row'])))
        for f, items in by_file.items():
            ii = np.array([a for a, _ in items]); ee = np.array([b for _, b in items])
            for j, k in enumerate(HORIZONS):
                out[ii, j] = future_returns(arrays[f], ee, k)
        R[s] = out

    alphas, labels, report = [], {s: np.zeros_like(orig[s]) for s in idx}, {}
    for j, k in enumerate(HORIZONS):
        stat_share = float((orig['train'][:, j] == 1).mean())
        alpha = float(np.quantile(np.abs(R['train'][:, j]), stat_share))
        alphas.append(alpha)
        for s in idx:
            r = R[s][:, j]
            labels[s][:, j] = np.where(r > alpha, 0, np.where(r < -alpha, 2, 1))
        report[f'k{k}'] = {'alpha': alpha, 'target_stationary_share_train': stat_share,
                           **{s: {c: round(float((labels[s][:, j] == ci).mean()), 3)
                                  for ci, c in enumerate(('Up', 'Stationary', 'Down'))} for s in idx},
                           'agreement_with_original_labels_test': round(float((labels['test'][:, j] == orig['test'][:, j]).mean()), 3)}
    np.savez_compressed(data_dir / 'labels_forward.npz', train=labels['train'].astype(np.int8),
                        val=labels['val'].astype(np.int8), test=labels['test'].astype(np.int8),
                        returns_train=R['train'].astype(np.float32), returns_val=R['val'].astype(np.float32),
                        returns_test=R['test'].astype(np.float32), alphas=np.array(alphas), horizons=np.array(HORIZONS))
    json.dump(report, open(data_dir / 'labels_forward_summary.json', 'w'), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
