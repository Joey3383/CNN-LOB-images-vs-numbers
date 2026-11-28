"""FI-2010 -> matched OHLC images and numerical arrays.

Group project, DL4CV (Bocconi 20600). Research question: given the same information and the
same normalisation, how does predictive capacity change when FI-2010 data are represented as
pixel-based charts rather than as numerical sequences?

Representations produced for every sample (all share the SAME endpoint and the SAME label):
  image_A   (64, 60) uint8   OHLC chart of the best bid, 20 bars x 3 pixels (Jiang, Kelly & Xiu style)
  image_B   (64, 60) uint8   same chart + moving-average line of the bar closes
  numeric_A (4, 20)  float32 the same normalised O, H, L, C values as image_A
  numeric_B (5, 20)  float32 the same normalised O, H, L, C, MA values as image_B
  image_Bx  (64, 60) uint8   variant of B: causal EXPANDING mean of the closes inside the window (no extra history)
  numeric_Bx(5, 20)  float32 the same normalised O, H, L, C, expanding-mean values as image_Bx
  image_C   (60, 60) uint8   book quantities: log size at the 10 ask + 10 bid levels, averaged per bar, as a heatmap
  numeric_C (20, 20) float32 the same normalised book quantities (levels x bars)
  labels    (5,)     int8    FI-2010 labels for horizons k = 10, 20, 30, 50, 100; 0=Up, 1=Stationary, 2=Down

Rules enforced (team rules, 13 Nov 2026):
  * every window lies inside one stock and one trading day (one verified segment)
  * chronological split: days 1-6 train, day 7 validation, days 8-10 test
  * the future needed by the label stays inside the segment (future guard)
  * images and numbers share endpoint and label
  * per-window normalisation uses only observed past values
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HORIZONS = (10, 20, 30, 50, 100)
CLASS_NAMES = ('Up', 'Stationary', 'Down')        # FI-2010 original labels 1, 2, 3
BEST_BID_COL = 2                                  # X columns per level: ask price, ask size, bid price, bid size
TICK = 1e-4                                       # FI-2010 DecPre price grid
# book-size columns, ordered top to bottom as drawn: ask level 10 ... ask level 1, bid level 1 ... bid level 10
SIZE_COLS = [4 * l + 1 for l in range(9, -1, -1)] + [4 * l + 3 for l in range(10)]


@dataclass(frozen=True)
class Config:
    window: int = 100          # observations shown in the image
    group: int = 5             # observations per OHLC bar  -> 20 bars
    height: int = 64           # image rows
    bar_width: int = 3         # pixels per bar (open | high-low | close) -> width 60
    ma_bars: int = 20          # moving average length in bars (= bars in the image, as in Jiang et al.)
    stride: int = 5            # step between consecutive window endpoints (one bar)
    future_guard: int = 100    # rows kept free at the end of a segment for the label's future (max horizon)

    @property
    def n_bars(self):
        return self.window // self.group

    @property
    def width(self):
        return self.n_bars * self.bar_width

    @property
    def history(self):
        """Observations needed before (and including) the endpoint: the image window plus MA look-back."""
        return self.window + (self.ma_bars - 1) * self.group


# ----------------------------------------------------------------------------- loading
def load_fi2010_txt(path):
    """FI-2010 TXT (149 rows x N) -> X (N, 40) float64, labels (N, 5) int8 in {0,1,2}.

    Reads one row at a time and keeps only the 40 LOB rows and the 5 label rows.
    """
    path = Path(path)
    X, Y, n, rows = [], [], None, 0
    with path.open('r', encoding='ascii') as fh:
        for i, line in enumerate(fh):
            rows += 1
            if i < 40 or 144 <= i < 149:
                v = np.array(line.split(), dtype=np.float64)
                n = len(v) if n is None else n
                if len(v) != n or not np.isfinite(v).all():
                    raise ValueError(f'{path.name}: bad row {i}')
                if i < 40:
                    X.append(v)
                else:
                    if not np.isin(v, (1, 2, 3)).all():
                        raise ValueError(f'{path.name}: labels must be 1, 2, 3')
                    Y.append(v.astype(np.int8) - 1)
    if rows != 149:
        raise ValueError(f'{path.name}: expected 149 rows, found {rows}')
    return np.column_stack(X), np.column_stack(Y)


def stock_blocks(X, jump=0.05):
    """Start indices of contiguous stock blocks (log mid-price jump > 5% between consecutive rows)."""
    mid = (X[:, 0] + X[:, 2]) / 2
    cuts = np.where(np.abs(np.diff(np.log(mid))) > jump)[0] + 1
    return [0] + cuts.tolist() + [len(X)]


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- representations
def ohlc_bars(prices, group):
    """(group * n_bars,) -> (n_bars, 4) with Open, High, Low, Close of each consecutive group."""
    g = np.asarray(prices, dtype=np.float64).reshape(-1, group)
    return np.column_stack([g[:, 0], g.max(1), g.min(1), g[:, -1]])


def _rows(z, height):
    return np.clip(np.rint((height - 1) * (1.0 - z)), 0, height - 1).astype(np.int64)


def _draw_line(img, r0, c0, r1, c1):
    """Bresenham line between two pixels (inclusive), value 255."""
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r1 >= r0 else -1), (1 if c1 >= c0 else -1)
    err = dc - dr
    r, c = r0, c0
    while True:
        img[r, c] = 255
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr


def make_sample(prices_hist, cfg: Config = Config()):
    """Build all representations from the best-bid history ending at the endpoint.

    prices_hist: the last cfg.history best-bid values (oldest first); the last value is the endpoint.
    Only these past values are used, so the normalisation is causal.
    """
    p = np.asarray(prices_hist, dtype=np.float64)
    if p.shape != (cfg.history,):
        raise ValueError(f'expected {cfg.history} prices, got {p.shape}')
    all_bars = ohlc_bars(p, cfg.group)                       # (n_bars + ma_bars - 1, 4)
    bars = all_bars[-cfg.n_bars:]                            # the 20 bars shown
    closes = all_bars[:, 3]
    ma = np.convolve(closes, np.ones(cfg.ma_bars) / cfg.ma_bars, mode='valid')[-cfg.n_bars:]  # causal MA of closes

    expanding = np.cumsum(bars[:, 3]) / np.arange(1, cfg.n_bars + 1)   # mean of the closes seen so far in the window
    # a mean of closes always lies inside [min Low, max High]; clipping removes floating-point excess so that
    # image Bx uses exactly the same scaling limits as image A
    expanding = np.clip(expanding, bars[:, 2].min(), bars[:, 1].max())

    out = {}
    for name, extra in (('A', None), ('B', ma), ('Bx', expanding)):
        vals = bars if extra is None else np.column_stack([bars, extra])
        lo, hi = vals.min(), vals.max()                      # one pair of limits for the whole window
        z = np.full_like(vals, 0.5) if hi <= lo else (vals - lo) / (hi - lo)
        img = np.zeros((cfg.height, cfg.width), dtype=np.uint8)
        r = _rows(z, cfg.height)
        for j in range(cfg.n_bars):
            c = cfg.bar_width * j
            ro, rh, rl, rc = r[j, 0], r[j, 1], r[j, 2], r[j, 3]
            img[ro, c] = 255                                 # open: left pixel
            img[min(rh, rl):max(rh, rl) + 1, c + 1] = 255    # high-low: centre column
            img[rc, c + 2] = 255                             # close: right pixel
        if extra is not None:                                # MA line through bar centres
            for j in range(cfg.n_bars - 1):
                _draw_line(img, r[j, 4], cfg.bar_width * j + 1, r[j + 1, 4], cfg.bar_width * (j + 1) + 1)
        out[f'image_{name}'] = img
        out[f'numeric_{name}'] = z.T.astype(np.float32)      # (features, bars): time left -> right
        out[f'scale_{name}'] = (lo, hi)
    out['ohlc'] = bars
    out['ma'] = ma
    out['expanding'] = expanding
    return out


def make_book_sample(sizes, cfg: Config = Config()):
    """Book quantities of the window -> image_C (60, 60) uint8 and numeric_C (20, 20) float32.

    sizes: (cfg.window, 20) sizes at SIZE_COLS for the 100 observations of the image window (oldest first).
    Each bar = mean of 5 observations; values are log-transformed (sizes are heavy-tailed) and min-max scaled
    with one pair of limits over the whole window, using only these observed values.
    Rows: ask level 10 (top) ... ask level 1, bid level 1 ... bid level 10 (bottom); columns: bars, oldest left.
    """
    v = np.log(np.maximum(np.asarray(sizes, dtype=np.float64), 1e-8))
    if v.shape != (cfg.window, len(SIZE_COLS)):
        raise ValueError(f'expected {(cfg.window, len(SIZE_COLS))}, got {v.shape}')
    bars = v.reshape(cfg.n_bars, cfg.group, -1).mean(1).T          # (20 levels, 20 bars)
    lo, hi = bars.min(), bars.max()
    z = np.full_like(bars, 0.5) if hi <= lo else (bars - lo) / (hi - lo)
    cell = cfg.bar_width                                             # 3 x 3 pixels per (level, bar)
    img = np.kron(np.rint(255 * z), np.ones((cell, cell))).astype(np.uint8)
    return {'image_C': img, 'numeric_C': z.astype(np.float32), 'scale_C': (lo, hi)}


# ----------------------------------------------------------------------------- windows
def endpoints_in_segment(start, stop, cfg: Config = Config()):
    """Endpoint rows e (inclusive) inside [start, stop): full history and label future stay inside."""
    first = start + cfg.history - 1
    last = stop - 1 - cfg.future_guard
    if last < first:
        return np.array([], dtype=np.int64)
    return np.arange(first, last + 1, cfg.stride, dtype=np.int64)


def split_of_day(day):
    if 1 <= day <= 6:
        return 'train'
    if day == 7:
        return 'val'
    if 8 <= day <= 10:
        return 'test'
    raise ValueError(day)


def export_split(arrays, segments, split, out_dir, cfg: Config = Config(), n_previews=12):
    """Write all samples of one split to out_dir/<split>.npz and out_dir/<split>_index.csv.

    arrays: {file_name: (X, Y)}; segments: manifest rows (dicts) already restricted to verified segments.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    segs = [s for s in segments if s['split'] == split]
    ends = [(s, endpoints_in_segment(s['start'], s['stop'], cfg)) for s in segs]
    n = int(sum(len(e) for _, e in ends))
    imgA = np.zeros((n, cfg.height, cfg.width), np.uint8)
    imgB = np.zeros_like(imgA)
    numA = np.zeros((n, 4, cfg.n_bars), np.float32)
    numB = np.zeros((n, 5, cfg.n_bars), np.float32)
    imgBx = np.zeros_like(imgA)
    numBx = np.zeros_like(numB)
    imgC = np.zeros((n, len(SIZE_COLS) * cfg.bar_width, cfg.width), np.uint8)
    numC = np.zeros((n, len(SIZE_COLS), cfg.n_bars), np.float32)
    lab = np.zeros((n, len(HORIZONS)), np.int8)
    index = []
    i = 0
    for s, e_rows in ends:
        X, Y = arrays[s['file']]
        bid = X[:, BEST_BID_COL]
        for e in e_rows:
            smp = make_sample(bid[e - cfg.history + 1:e + 1], cfg)
            imgA[i], imgB[i] = smp['image_A'], smp['image_B']
            numA[i], numB[i] = smp['numeric_A'], smp['numeric_B']
            imgBx[i], numBx[i] = smp['image_Bx'], smp['numeric_Bx']
            book = make_book_sample(X[e - cfg.window + 1:e + 1][:, SIZE_COLS], cfg)
            imgC[i], numC[i] = book['image_C'], book['numeric_C']
            lab[i] = Y[e]
            index.append({'sample': i, 'sample_id': f"{s['file']}:{int(e)}", 'file': s['file'], 'end_row': int(e),
                          'first_image_row': int(e - cfg.window + 1), 'first_history_row': int(e - cfg.history + 1),
                          'stock': s['stock'], 'day': s['day'], 'split': split,
                          'scale_A_low': smp['scale_A'][0], 'scale_A_high': smp['scale_A'][1],
                          'scale_B_low': smp['scale_B'][0], 'scale_B_high': smp['scale_B'][1],
                          'scale_C_low': book['scale_C'][0], 'scale_C_high': book['scale_C'][1]})
            i += 1
    np.savez_compressed(out_dir / f'{split}.npz', image_A=imgA, image_B=imgB, numeric_A=numA, numeric_B=numB,
                        image_Bx=imgBx, numeric_Bx=numBx, image_C=imgC, numeric_C=numC, labels=lab, end_row=np.array([r['end_row'] for r in index], np.int64),
                        stock=np.array([r['stock'] for r in index], np.int8),
                        day=np.array([r['day'] for r in index], np.int8))
    with (out_dir / f'{split}_index.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]) if index else ['sample'])
        w.writeheader()
        w.writerows(index)
    counts = {'samples': n, 'by_stock_day': {}}
    for r in index:
        k = f"stock{r['stock']}_day{r['day']}"
        counts['by_stock_day'][k] = counts['by_stock_day'].get(k, 0) + 1
    counts['label_counts'] = {f'k{h}': {c: int((lab[:, j] == ci).sum()) for ci, c in enumerate(CLASS_NAMES)}
                              for j, h in enumerate(HORIZONS)}
    return counts, imgA, imgB, lab, index


def config_dict(cfg: Config = Config()):
    d = asdict(cfg)
    d.update({'n_bars': cfg.n_bars, 'width': cfg.width, 'history': cfg.history, 'price_series': 'best bid (col 2)',
              'horizons': HORIZONS, 'class_order': CLASS_NAMES})
    return d
