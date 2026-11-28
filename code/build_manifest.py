"""Build and verify the stock/day manifest for FI-2010 (NoAuction, DecPre).

Train_CF_7 = days 1-7 concatenated per stock (stock-major order). In the official archive,
Train_CF_1 contains day 1 and Test_CF_k contains day k+1. For each stock we check that

    [day1 | day2 | ... | day7]  ==  that stock's block inside Train_CF_7   (all 40 features and 5 labels)

If every stock matches exactly, the day boundaries inside Train_CF_7 are verified, not inferred.
Days 8, 9, 10 are Test_CF_7, Test_CF_8, Test_CF_9 (one file per day).
Usage: python build_manifest.py <folder with the DecPre txt files> <output manifest.csv>
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fi2010_images import load_fi2010_txt, sha256, split_of_day, stock_blocks  # noqa: E402


def main(folder, out_csv):
    folder = Path(folder)
    f = lambda kind, k: folder / f'{kind}_Dst_NoAuction_DecPre_CF_{k}.txt'
    day_files = {1: f('Train', 1), **{d: f('Test', d - 1) for d in range(2, 11)}}
    train7 = f('Train', 7)
    X7, Y7 = load_fi2010_txt(train7)
    b7 = stock_blocks(X7)
    assert len(b7) == 6, f'Train_CF_7: expected 5 stock blocks, found {len(b7) - 1}'

    per_day = {}
    for d in range(1, 8):
        X, Y = load_fi2010_txt(day_files[d])
        b = stock_blocks(X)
        assert len(b) == 6, f'day {d}: expected 5 stock blocks, found {len(b) - 1}'
        per_day[d] = (X, Y, b)

    rows = []
    for s in range(5):
        cursor = b7[s]
        for d in range(1, 8):
            X, Y, b = per_day[d]
            n = b[s + 1] - b[s]
            same_X = np.array_equal(X[b[s]:b[s + 1]], X7[cursor:cursor + n])
            same_Y = np.array_equal(Y[b[s]:b[s + 1]], Y7[cursor:cursor + n])
            if not (same_X and same_Y):
                raise SystemExit(f'MISMATCH stock {s + 1} day {d}: features {same_X}, labels {same_Y}')
            rows.append({'file': train7.name, 'start': cursor, 'stop': cursor + n, 'stock': s + 1, 'day': d,
                         'split': split_of_day(d),
                         'source_note': f'exact match of all 40 features + 5 labels with stock block {s + 1} of '
                                        f'{day_files[d].name}'})
            cursor += n
        assert cursor == b7[s + 1], f'stock {s + 1}: days do not cover the Train_CF_7 block'

    for d in (8, 9, 10):
        X, _ = load_fi2010_txt(day_files[d])
        b = stock_blocks(X)
        assert len(b) == 6
        for s in range(5):
            rows.append({'file': day_files[d].name, 'start': b[s], 'stop': b[s + 1], 'stock': s + 1, 'day': d,
                         'split': 'test', 'source_note': f'{day_files[d].name} is day {d}; stock block {s + 1} '
                                                         '(log mid-price jump > 5%)'})

    with open(out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(Path(out_csv).with_suffix('.sha256.txt'), 'w') as fh:
        for p in [train7] + [day_files[d] for d in range(1, 11)]:
            fh.write(f'{sha256(p)}  {p.name}\n')
    print(f'verified manifest: {len(rows)} segments -> {out_csv}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
