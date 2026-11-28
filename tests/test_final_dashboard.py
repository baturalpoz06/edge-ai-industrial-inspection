"""Task 021 contracts for the integrated, local-only inspection dashboard."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from dashboard.catalog import Catalog
from dashboard.render import encode_frame
from tests import test_dashboard as fixtures


@pytest.mark.requires_artifacts
def test_catalog_only_lists_frozen_512_categories():
    catalog = Catalog()
    assert list(catalog.categories) == ['bottle', 'leather', 'carpet', 'screw']
    assert catalog.project['backend'] == 'pytorch-cuda-reference'
    assert catalog.project['calibration_normals'] == 210
    assert [len(catalog.frames(category, 'test')) for category in catalog.categories] == [83, 124, 117, 160]
    for category in catalog.categories:
        assert len(catalog.frames(category, 'demo')) == 8
        assert not catalog.categories[category]['sources']['test'][0]['name'].startswith('/')
    with pytest.raises(ValueError):
        catalog.frames('pill', 'test')


def test_overlay_and_grid_never_add_positive_pixels():
    rgb = np.full((500, 400, 3), 110, dtype=np.uint8)
    grid = np.zeros((256, 256), np.float32)
    grid[8, 9] = 1.
    grid[30:44, 20:44] = 2.
    grid[34:37, 23:26] = 0.
    mask = grid > 1.
    assets = encode_frame(rgb, {'anomaly_map': grid, 'mask': mask, 'pixel_threshold': 1.})
    original, overlay, binary = (np.asarray(Image.open(io.BytesIO(assets[name + '.png'])))
                                  for name in ('original', 'overlay', 'mask'))
    np.testing.assert_array_equal(original[~mask], overlay[~mask])
    np.testing.assert_array_equal(binary[..., 0] != 0, mask)
    np.testing.assert_array_equal(np.load(io.BytesIO(assets['map.npy']), allow_pickle=False), grid)
    assert 'ground-truth.png' not in assets


class TestFinalHTTP:
    setUp = fixtures.HTTPTests.setUp
    tearDown = fixtures.HTTPTests.tearDown
    request = fixtures.HTTPTests.request
    post = fixtures.HTTPTests.post

    @pytest.fixture(autouse=True)
    def local_server(self):
        self.setUp()
        try:
            yield
        finally:
            self.tearDown()

    def upload(self, encoded, *, category='bottle', headers=None):
        return self.request('/api/upload', 'POST', encoded, {
            'Origin': f'http://127.0.0.1:{self.port}', 'X-Session-Token': self.server.token,
            'Content-Type': 'application/octet-stream', 'X-Category': category,
            'X-Session-Id': self.c.sid or 'none', **(headers or {}),
        })

    def test_single_catalog_sample_and_timing(self, monkeypatch):
        def annotation(*_):
            mask = np.zeros((256, 256), dtype=bool)
            mask[4, 5] = True
            return mask

        monkeypatch.setattr(fixtures.FixtureCatalog, 'ground_truth', annotation, raising=False)
        status, headers, data = self.post({'action': 'inspect', 'session_id': None, 'category': 'bottle',
                                          'source': 'test', 'sample': 2, 'evaluation': True})
        assert status == 200 and 'json;dur=' in headers['Server-Timing']
        key = json.loads(data)['session_id']
        state = fixtures.wait(self.c, lambda s: s['state'] == 'STOPPED')
        assert state['total_frames'] == state['frames'] == 1
        assert state['latest']['image_id'] == 'bottle/test/good/002.png'
        assert state['latest']['quality'] is None and state['observed_replay_fps'] is None
        assert state['latest']['timing']['dashboard_work_ms'] >= state['latest']['timing']['frame_processing_ms']
        status, _, raw = self.request(f'/api/frame/{key}/1/ground-truth.png')
        assert status == 200
        raster = np.asarray(Image.open(io.BytesIO(raw)))
        assert np.count_nonzero(raster) == 1 and raster[4, 5] == 255

    def test_missing_evaluation_annotation_does_not_block_prediction(self, monkeypatch):
        def missing(*_):
            raise FileNotFoundError('missing annotation')

        monkeypatch.setattr(fixtures.FixtureCatalog, 'ground_truth', missing, raising=False)
        assert self.post({'action': 'inspect', 'session_id': None, 'category': 'bottle',
                          'source': 'test', 'sample': 1, 'evaluation': True})[0] == 200
        state = fixtures.wait(self.c, lambda s: s['state'] == 'STOPPED')
        assert state['latest']['decision'] == 'NORMAL'
        assert state['latest']['ground_truth'] == 'UNAVAILABLE'

    def test_upload_validation_recovery_and_annotations_hidden(self):
        assert self.upload(b'not an image')[0] == 400
        assert self.c.snapshot()['state'] == 'IDLE'
        assert self.upload(b'not an image', headers={'X-Session-Token': 'wrong'})[0] == 403
        assert self.upload(b'not an image', headers={'X-Session-Id': 'a' * 32})[0] == 409
        assert self.upload(b'not an image', category='pill')[0] == 400
        stream = io.BytesIO()
        Image.new('RGB', (10, 12), (20, 30, 40)).save(stream, 'PNG')
        status, _, body = self.upload(stream.getvalue())
        assert status == 200
        sid = json.loads(body)['session_id']
        state = fixtures.wait(self.c, lambda s: s['state'] == 'STOPPED')
        assert state['source'] == 'upload' and state['latest']['ground_truth'] is None
        assert self.request(f'/api/frame/{sid}/1/ground-truth.png')[0] == 404


@pytest.mark.historical
def test_renderer_and_dashboard_source_lineage():
    from multicategory.state import digest

    expected = json.loads(Path('docs/evidence/TASK_011/source-transitions.json').read_text())['changes']
    migration = json.loads(Path('outputs/task021/audit.json').read_text())['current_sources_before']
    for path, transition in expected.items():
        assert digest(transition['archive']) == transition['before_sha256']
        if path in migration:
            assert digest(migration[path]['archive']) == migration[path]['sha256'] == transition['after_sha256']
        else:
            assert digest(path) == transition['after_sha256']
