"""Shared fixtures: a small synthetic dataset and pipeline (mock LLM + mock vision), built once per test session."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from travel_reco.config import load_settings  # noqa: E402
from travel_reco.data import DataStore  # noqa: E402
from travel_reco.data.generator import generate_dataset  # noqa: E402
from travel_reco.orchestrator import RecoPipeline  # noqa: E402


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    s = load_settings()
    s.data.data_dir = str(tmp_path_factory.mktemp("data"))
    s.llm.backend, s.vlm.backend, s.vlm.detector_backend = "mock", "mock", "mock"
    return s


@pytest.fixture(scope="session")
def store(settings):
    generate_dataset(settings.data_path, n_users=60, seed=1)
    return DataStore(settings.data_path)


@pytest.fixture(scope="session")
def pipe(store, settings):
    return RecoPipeline(store, settings)
