"""Pytest configuration and fixtures for L16 Processor tests."""

import pytest
from pathlib import Path

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir():
    """Return the path to the test fixtures directory."""
    return FIXTURES_DIR


@pytest.fixture
def sample_lri_path(fixtures_dir):
    """Return path to a sample LRI file (if available)."""
    sample = fixtures_dir / "sample_lri" / "L16_00078.lri"
    if not sample.exists():
        pytest.skip("Sample LRI file not available")
    return sample
