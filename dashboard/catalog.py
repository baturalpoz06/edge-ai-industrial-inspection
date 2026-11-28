"""Verified PatchCore 512 replay cohort, optional annotations, and benchmark metadata.

All identities come from the integrity-checked operational artifact bundle
(``inspection.artifacts``). Dataset images and annotations are read from the
separately configured MVTec AD root and are hash-checked before use.
"""

from pathlib import PurePosixPath

from baseline.data import load_mask, matching_mask
from high_resolution_patchcore.protocol import CATEGORIES
from inspection.artifacts import ENV_DATASET_ROOT, dataset_root, load_manifest
from multicategory.state import digest


DEMO_BOTTLE_GROUPS = ('good', 'broken_small', 'broken_large', 'contamination')
PROJECT_KEYS = ('backend', 'scope', 'historical_images', 'calibration_normals', 'metrics', 'historical_benchmark')


def check_file(path, expected, label):
    if digest(path) != expected:
        raise ValueError(f'Frozen {label} identity changed')


class Catalog:
    def __init__(self, artifact_root=None, dataset=None):
        manifest = load_manifest(artifact_root)
        self.root = (dataset if dataset is not None else dataset_root()).resolve()
        if not self.root.is_dir():
            raise ValueError(f'Dataset root not found at {self.root}. Set {ENV_DATASET_ROOT} to the MVTec AD root.')
        reference = manifest.get('evaluation_reference')
        if not isinstance(reference, dict) or any(key not in reference for key in PROJECT_KEYS):
            raise ValueError('Artifact bundle lacks the frozen evaluation reference')
        if reference['backend'] != manifest['model'].get('default_backend'):
            raise ValueError('Frozen evaluation reference and runtime recommendation differ')
        self.project = {key: reference[key] for key in PROJECT_KEYS}
        self.annotations = {}
        self.categories = {}
        self.entries = {}
        self.demos = {}
        for category in CATEGORIES:
            entry = manifest['categories'].get(category)
            if entry is None:
                continue
            self.entries[category] = [{'name': row['name'], 'sha256': row['sha256']} for row in entry['replay']]
            self.annotations[category] = dict(entry.get('annotations', {}))
            paths = [row['name'] for row in self.entries[category]]
            groups = sorted({PurePosixPath(p).parts[2] for p in paths} - {'good'})
            groups = DEMO_BOTTLE_GROUPS if category == 'bottle' else ('good', *groups[:3])
            self.demos[category] = [row for group in groups
                                    for row in [r for r in self.entries[category] if
                                                PurePosixPath(r['name']).parts[2] == group][:2]]
            if len(self.demos[category]) != 8:
                raise ValueError(f'Missing approved demo samples for {category}')
            bank = entry['memory_bank']['path']
            self.categories[category] = {
                'available': True, 'memory_bank_sha256': manifest['files'][bank]['sha256'],
                'sources': {key: [{'name': row['name']} for row in rows] for key, rows in
                            [('demo', self.demos[category]), ('test', self.entries[category])]},
            }
        if not self.categories:
            raise ValueError('Artifact bundle contains no validated category')

    def frames(self, category, source):
        if category not in self.entries or source not in ('demo', 'test'):
            raise ValueError('Select a validated category and approved source')
        rows = self.demos[category] if source == 'demo' else self.entries[category]
        if not 0 < len(rows) <= 1000:
            raise ValueError('Approved replay size is outside bounds')
        return [dict(row) for row in rows]

    def _local_file(self, parts, expected):
        path = self.root.joinpath(*parts)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError('Dataset symlink escape')
        if any(p.is_symlink() for p in [path, *path.parents] if p != self.root and p.is_relative_to(self.root)):
            raise ValueError('Dataset symlinks are not accepted')
        if not path.is_file() or path.stat().st_size > 32 * 1024**2:
            raise ValueError('Missing or oversized approved image')
        check_file(path, expected, 'approved image')
        return path

    def checked_path(self, record, category):
        name = record['name']
        parts = PurePosixPath(name).parts
        if (len(parts) != 4 or parts[:2] != (category, 'test') or '\\' in name
                or '..' in parts or name.startswith('/')):
            raise ValueError('Unsafe approved source identifier')
        return self._local_file(parts, record['sha256'])

    def ground_truth(self, record, category):
        name = matching_mask(record['name'])
        if name is None:
            return None
        parts = PurePosixPath(name).parts
        if parts[:2] != (category, 'ground_truth'):
            raise ValueError('Evaluation annotation category mismatch')
        expected = self.annotations.get(category, {}).get(name)
        if expected is None:
            raise ValueError('Missing frozen annotation identity')
        self._local_file(parts, expected)
        return load_mask(self.root, record['name'], 256).astype(bool)
