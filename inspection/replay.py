"""Deterministic sequential source and a one-frame-at-a-time control state."""
from pathlib import Path
import math
from inspection.registry import SOURCE

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def select_frames(category, image=None, folder=None, demo=False):
    if sum([image is not None, folder is not None, bool(demo)]) > 1:
        raise ValueError('Select exactly one image source')
    if image is not None:
        paths = [Path(image)]
    elif demo:
        if category != 'bottle':
            raise ValueError('Deterministic defect demo is specified for Bottle only')
        root = SOURCE/'dataset/bottle/test'
        paths = []
        for kind in ['good', 'broken_small', 'broken_large', 'contamination']:
            selected = sorted((root/kind).glob('*.png'))[:2]
            if len(selected) != 2:
                raise ValueError('Missing deterministic Bottle demo samples: '+kind)
            paths.extend(selected)
    else:
        root = Path(folder) if folder is not None else SOURCE/'dataset'/category/'test'
        if not root.is_dir():
            raise FileNotFoundError(root)
        paths = []
        for p in root.rglob('*'):
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                paths.append(p)
                if len(paths) > 10000:
                    raise ValueError('Replay manifest exceeds 10000 paths; choose a smaller folder')
        paths.sort()
    if not paths:
        raise ValueError('No supported replay images found')
    if len(paths) > 10000:
        raise ValueError('Replay manifest exceeds 10000 paths; choose a smaller folder')
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)
        if p.suffix.lower() not in EXTENSIONS:
            raise ValueError('Unsupported image extension: '+str(p))
    return paths


class Replay:
    """No decoded-frame queue. Paused next-frame consumes exactly one path."""
    def __init__(self, paths):
        self.paths = list(paths)
        self.index = 0
        self.paused = False
        self.stopped = False
        self.step = False

    @property
    def done(self):
        return self.stopped or self.index >= len(self.paths)

    def control(self, command):
        if command in ['q', '\x1b']:
            self.stopped = True
        elif command in ['p', ' ']:
            self.paused = not self.paused
            self.step = False
        elif command == 'r':
            self.paused = False
            self.step = False
        elif command == 'n':
            self.paused = True
            self.step = True

    def take(self):
        if self.done or (self.paused and not self.step):
            return None
        self.step = False
        p = self.paths[self.index]
        self.index += 1
        return p


def replay_delay(frame_start, now, fps):
    if not math.isfinite(fps) or fps <= 0 or fps > 240:
        raise ValueError('Replay FPS must be finite and in (0, 240]')
    return max(0., frame_start+1/fps-now)
