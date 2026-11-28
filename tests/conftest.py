"""Public test contract: portable unit tests run by default.

Two opt-in groups are skipped unless their external inputs are configured:

* ``requires_artifacts``: needs a prepared operational artifact bundle
  (``INSPECTION_ARTIFACT_ROOT``) and, for dataset replay, the MVTec AD root
  (``INSPECTION_DATASET_ROOT``). Tests that also need CUDA skip without it.
* ``requires_research_source``: needs the research store layout
  (``INSPECTION_RESEARCH_SOURCE_ROOT`` with ``dataset/`` and ``weights/``).
* ``historical``: integrity checks of the private research archive. They run
  only from a full research checkout with ``INSPECTION_HISTORICAL_EVIDENCE=1``.
"""
import os

import pytest


def _artifacts_configured():
    return bool(os.environ.get('INSPECTION_ARTIFACT_ROOT')) and bool(os.environ.get('INSPECTION_DATASET_ROOT'))


def pytest_collection_modifyitems(config, items):
    artifacts = pytest.mark.skip(reason='Set INSPECTION_ARTIFACT_ROOT and INSPECTION_DATASET_ROOT (docs/ARTIFACTS.md)')
    research = pytest.mark.skip(reason='Set INSPECTION_RESEARCH_SOURCE_ROOT to the research store (docs/ARTIFACTS.md)')
    historical = pytest.mark.skip(reason='Requires the private research archive and INSPECTION_HISTORICAL_EVIDENCE=1')
    for item in items:
        if item.get_closest_marker('requires_artifacts') and not _artifacts_configured():
            item.add_marker(artifacts)
        if item.get_closest_marker('requires_research_source') and not os.environ.get('INSPECTION_RESEARCH_SOURCE_ROOT'):
            item.add_marker(research)
        if item.get_closest_marker('historical') and os.environ.get('INSPECTION_HISTORICAL_EVIDENCE') != '1':
            item.add_marker(historical)
