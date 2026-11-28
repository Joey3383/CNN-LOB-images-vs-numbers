"""Temporal masking of representation A, shared by notebooks 3, 4 and 5.

The functions are taken verbatim from notebook 3 (section 3), so that the three notebooks
apply exactly the same perturbation to exactly the same test samples:

* sample selection: only test samples whose recomputed 20-bar moving average (image B)
  stays inside the [0, 1] display range for every masked block are eligible; 3,000 of them
  are drawn with seed 3. Eligibility depends on the inputs only, never on labels.
* masking: the O, H, L, C values of five consecutive bars are replaced by the mean close
  of the OTHER fifteen bars (normalised coordinates of the window are kept).
* images: the masked chart is redrawn, and only the affected pixel columns are copied into
  the stored image, so every untouched pixel is identical to the image used in training.
"""
import numpy as np

BLOCKS = {'none': None, 'bars 1-5': (0, 5), 'bars 6-10': (5, 10),
          'bars 11-15': (10, 15), 'bars 16-20 (most recent)': (15, 20)}
N_MASK = 3000
SELECTION_SEED = 3


def draw_A(z):
    """Vectorised redraw of image A from numbers A: (N, 4, 20) -> (N, 64, 60) uint8 (notebook 1 rule)."""
    n = len(z)
    r = np.clip(np.rint(63 * (1 - z.astype(np.float64))), 0, 63).astype(int)       # rows of O, H, L, C
    img = np.zeros((n, 64, 60), np.uint8)
    ii = np.arange(n)[:, None]
    cols = 3 * np.arange(20)[None, :]
    img[ii, r[:, 0], cols] = 255                                                     # open: left pixel
    img[ii, r[:, 3], cols + 2] = 255                                                 # close: right pixel
    lo, hi = np.minimum(r[:, 1], r[:, 2]), np.maximum(r[:, 1], r[:, 2])
    rows = np.arange(64)[None, :, None]
    img[:, :, 1::3] = np.where((rows >= lo[:, None, :]) & (rows <= hi[:, None, :]), 255, 0)   # high-low line
    return img


def eligible_B_counterfactuals(z):
    """Samples whose exact recomputed rolling MA stays in [0, 1] for every masked block (inputs only)."""
    closes = z[:, 3, :].astype(np.float64)
    original_ma = z[:, 4, :].astype(np.float64)
    eligible = np.ones(len(z), dtype=bool)
    for start, end in ((0, 5), (5, 10), (10, 15), (15, 20)):
        visible = np.ones(20, dtype=bool); visible[start:end] = False
        reference = closes[:, visible].mean(axis=1)
        changes = np.zeros_like(closes)
        changes[:, start:end] = reference[:, None] - closes[:, start:end]
        new_ma = original_ma + np.cumsum(changes, axis=1) / 20
        eligible &= np.all((new_ma >= 0) & (new_ma <= 1), axis=1)
    return eligible


def masking_sample_indices(numeric_B, n=N_MASK, seed=SELECTION_SEED):
    """The common set of test indices used for masking in notebooks 3, 4 and 5."""
    eligible = eligible_B_counterfactuals(numeric_B)
    n = min(n, int(eligible.sum()))
    return np.sort(np.random.default_rng(seed).choice(np.flatnonzero(eligible), n, replace=False))


def masked(z, blk):
    """Flat OHLC intervention using ONLY the fifteen unmasked closes."""
    z = z.copy()
    if blk is not None:
        start, end = blk
        visible = np.ones(z.shape[2], dtype=bool)
        visible[start:end] = False
        reference = z[:, 3, visible].mean(axis=1)          # the masked closes do not enter their own replacement
        z[:, :4, start:end] = reference[:, None, None]
    return z


def splice_rendered_intervention(stored, rendered, first_pixel, last_pixel):
    """Copy ONLY the affected pixel columns of the redrawn image into the stored image."""
    if stored.shape != rendered.shape or stored.ndim != 3:
        raise ValueError('Expected equally shaped (N,H,W) uint8 image batches')
    if not (0 <= first_pixel < last_pixel <= stored.shape[2]):
        raise ValueError(f'Invalid raster intervention columns: {first_pixel}:{last_pixel}')
    output = stored.copy()
    output[:, :, first_pixel:last_pixel] = rendered[:, :, first_pixel:last_pixel]
    assert np.array_equal(output[:, :, :first_pixel], stored[:, :, :first_pixel])
    assert np.array_equal(output[:, :, last_pixel:], stored[:, :, last_pixel:])
    return output


def masked_inputs_A(numeric_A, image_A):
    """For every block: (masked numbers A, masked image A). 'none' returns the stored arrays unchanged."""
    out = {}
    for name, blk in BLOCKS.items():
        zm = masked(numeric_A, blk)
        img = image_A.copy() if blk is None else splice_rendered_intervention(image_A, draw_A(zm), 3 * blk[0], 3 * blk[1])
        out[name] = (zm, img)
    return out
