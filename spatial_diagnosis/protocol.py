"""Task 014 conventions fixed before reading experimental outcomes."""

from pathlib import Path

ROOT = Path('outputs/task014')
CATEGORIES = ('bottle', 'leather', 'carpet', 'screw')
VARIANTS = {
    'baseline': ('nearest', 4),
    'nearest': ('nearest', 4),
    'bilinear': ('bilinear', 4),
    'sigma0': ('nearest', 0),
    'sigma1': ('nearest', 1),
    'sigma2': ('nearest', 2),
}
DISTANCE_EDGES = (0, 4, 8, 16, 32, 64, float('inf'))
DISTANCE_NAMES = ('0–4', '>4–8', '>8–16', '>16–32', '>32–64', '>64')
SIZE_EDGES = (256, 1024)
SIZE_NAMES = ('small', 'medium', 'large')
SELECTION = (
    'Per category: first lexicographic normal, smallest and largest nonempty GT masks, '
    'and highest frozen baseline FP count among defect images. Break ties lexicographically. '
    'Deduplicate overlapping roles. The highest-FP example is a deliberately selected failure.'
)
STORAGE_LIMIT = 1024**3


def resize(grid, mode):
    import torch.nn.functional as functional

    if mode == 'bilinear':
        return functional.interpolate(grid, size=(256, 256), mode=mode, align_corners=False)
    return functional.interpolate(grid, size=(256, 256), mode=mode)
