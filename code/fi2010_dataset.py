"""PyTorch loading of the generated FI-2010 images/numbers and the two reference CNNs (team spec, 13 Nov 2026).

Example
-------
    from fi2010_dataset import FI2010Matched, CNN2D, CNN1D
    train = FI2010Matched('FI2010_images', 'train', representation='image_A', horizon=10)
    x, y = train[0]                       # x: (1, 64, 60) float32 in [0, 1], y: 0=Up, 1=Stationary, 2=Down
    model = CNN2D(in_channels=1)          # images;  CNN1D(in_channels=4 / 5 / 5 / 20) for numeric_A / B / Bx / C
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

HORIZONS = (10, 20, 30, 50, 100)
REPRESENTATIONS = ('image_A', 'image_B', 'image_Bx', 'image_C', 'numeric_A', 'numeric_B', 'numeric_Bx', 'numeric_C')


class FI2010Matched(Dataset):
    """One split, one representation, one horizon. Same sample order for every representation.

    numeric_as_image=True returns numeric arrays as (1, F, 20) so a 2D CNN can be applied to them too.
    """
    def __init__(self, folder, split, representation='image_A', horizon=10, numeric_as_image=False):
        if representation not in REPRESENTATIONS:
            raise ValueError(representation)
        data = np.load(f'{folder}/{split}.npz')
        self.x = data[representation]
        self.y = data['labels'][:, HORIZONS.index(horizon)].astype(np.int64)
        self.end_row = data['end_row']
        self.is_image = representation.startswith('image')
        self.numeric_as_image = numeric_as_image

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.is_image:
            x = x[None].astype(np.float32) / 255.0          # (1, 64, 60); image_C (1, 60, 60)
        else:
            x = x.astype(np.float32)                        # (F, 20)
            if self.numeric_as_image:
                x = x[None]                                 # (1, F, 20)
        return torch.from_numpy(x), torch.tensor(self.y[i])


def _block2d(cin, cout):
    return [nn.Conv2d(cin, cout, (5, 3), stride=1, padding=(2, 1), dilation=1), nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1), ceil_mode=True)]


class CNN2D(nn.Module):
    """Visual model: 3 blocks Conv 5x3 (32, 64, 128) -> BN -> LeakyReLU -> MaxPool 2x1,
    adaptive pooling to 1x5, flatten -> dropout -> linear (3 logits). Inspired by Jiang, Kelly & Xiu (2023)."""
    def __init__(self, in_channels=1, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(*_block2d(in_channels, 32), *_block2d(32, 64), *_block2d(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 5)), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(128 * 5, 3))

    def forward(self, x):
        return self.head(self.features(x))


class CNN1D(nn.Module):
    """Numerical model: features as channels, convolution along the 20 bars.
    Conv1D k3 (64) -> BN -> LeakyReLU -> pool; Conv1D k3 (128) -> BN -> LeakyReLU -> pool;
    Conv1D k3 (256) -> BN -> LeakyReLU; adaptive pooling to 5; flatten -> dropout -> linear (3 logits)."""
    def __init__(self, in_channels=4, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, 3, padding=1), nn.BatchNorm1d(64), nn.LeakyReLU(0.01), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.LeakyReLU(0.01), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1), nn.BatchNorm1d(256), nn.LeakyReLU(0.01))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(5), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256 * 5, 3))

    def forward(self, x):
        return self.head(self.features(x))
