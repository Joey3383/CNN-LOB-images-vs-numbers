"""Generate all matched images and numerical arrays for train / val / test from the verified manifest.

Usage: python export_all.py <folder with FI-2010 DecPre txt files> <segments_verified.csv> <output folder>
(the mid-prices used by notebooks 4-5 are written by export_mid_prices, called from notebook 1)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fi2010_images import (CLASS_NAMES, HORIZONS, Config, config_dict, export_split,  # noqa: E402
                           load_fi2010_txt, sha256)


def main(data_dir, manifest, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    with open(manifest) as f:
        segs = [dict(r, start=int(r['start']), stop=int(r['stop']), stock=int(r['stock']), day=int(r['day']))
                for r in csv.DictReader(f)]
    arrays = {name: load_fi2010_txt(data_dir / name) for name in sorted({s['file'] for s in segs})}

    summary = {'config': config_dict(cfg), 'manifest': Path(manifest).name, 'source_sha256': {},
               'splits': {}, 'checks': {}}
    for name in arrays:
        summary['source_sha256'][name] = sha256(data_dir / name)

    all_index = {}
    for split in ('train', 'val', 'test'):
        counts, imgA, imgB, lab, index = export_split(arrays, segs, split, out_dir, cfg)
        summary['splits'][split] = counts
        all_index[split] = index
        print(split, counts['samples'], {k: v for k, v in counts['label_counts']['k10'].items()})

    # ---------------------------------------------------------------- rule checks on what was written
    seg_by_file = {}
    for s in segs:
        seg_by_file.setdefault(s['file'], []).append(s)
    viol_segment, viol_split, viol_label = 0, 0, 0
    for split, index in all_index.items():
        lab = np.load(out_dir / f'{split}.npz')['labels']
        for r in index:
            inside = [s for s in seg_by_file[r['file']]
                      if s['start'] <= r['first_history_row'] and r['end_row'] + cfg.future_guard < s['stop']]
            if len(inside) != 1 or inside[0]['stock'] != r['stock'] or inside[0]['day'] != r['day']:
                viol_segment += 1
            if inside and inside[0]['split'] != split:
                viol_split += 1
            if not np.array_equal(lab[r['sample']], arrays[r['file']][1][r['end_row']]):
                viol_label += 1
    days = {split: sorted({r['day'] for r in idx}) for split, idx in all_index.items()}
    summary['checks'] = {
        'windows_outside_one_stock_day_or_without_label_future': viol_segment,
        'windows_in_wrong_split': viol_split,
        'stored_label_differs_from_source_label_at_endpoint': viol_label,
        'days_per_split': days,
        'images_and_numbers_share_index': True,
        'normalisation': 'per-window min-max over the observed bars (and MA for B, expanding mean for Bx; log book sizes for C); no future values',
    }
    print(json.dumps(summary['checks'], indent=1))
    with open(out_dir / 'dataset_summary.json', 'w') as f:
        json.dump(summary, f, indent=1)


def export_mid_prices(data_dir, manifest, out_dir):
    """Write <out_dir>/mid_prices.npz: the mid-price and the 5 official labels of every row of each source file.

    Only the files that contain samples are exported (those listed in the manifest: Train_CF_7 for days 1-7 and
    Test_CF_7, Test_CF_8, Test_CF_9 for days 8, 9, 10), in alphabetical order. Keys: files (names),
    mid_<i> (float64, (best ask + best bid) / 2) and labels_<i> (int8, 0 = Up, 1 = Stationary, 2 = Down).
    Used by notebooks 4 and 5 (forward-only labels and the analysis of the official labels).
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest) as f:
        files = sorted({r['file'] for r in csv.DictReader(f)})
    arrays = {'files': np.array(files)}
    for i, name in enumerate(files):
        X, Y = load_fi2010_txt(data_dir / name)
        arrays[f'mid_{i}'] = (X[:, 0] + X[:, 2]) / 2           # columns 0 and 2 = best ask and best bid prices
        arrays[f'labels_{i}'] = Y.astype(np.int8)
    np.savez_compressed(out_dir / 'mid_prices.npz', **arrays)
    return files


if __name__ == '__main__':
    main(*sys.argv[1:4])
