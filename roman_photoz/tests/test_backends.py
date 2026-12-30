"""Tests for the photo-z backend interface and RAD normalizer.

Purpose: lock the Phase 1 algorithm boundary so LePhare remains the default
backend and RAD column mapping stays stable before BPZ is added.
"""

from __future__ import annotations

import numpy as np
import pytest

from roman_photoz.backends import (
    CORE_RAD_PHOTOZ_COLUMNS,
    DEFAULT_ALGORITHM,
    PHOTOZ_COLUMN_MAP,
    RAD_PHOTOZ_COLUMNS,
    available_algorithms,
    get_backend,
    normalize_ancil_to_rad,
)
from roman_photoz.backends.lephare import LephareBackend


class TestBackendRegistry:
    def test_default_algorithm_is_lephare(self):
        """Purpose: production default must remain LePhare."""
        assert DEFAULT_ALGORITHM == "lephare"
        assert "lephare" in available_algorithms()

    def test_get_backend_returns_lephare(self):
        """Purpose: registry resolves lephare to LephareBackend."""
        backend = get_backend("lephare")
        assert isinstance(backend, LephareBackend)
        assert backend.id == "lephare"

    def test_get_backend_rejects_unknown_algorithm(self):
        """Purpose: unknown algorithm ids fail clearly before estimation."""
        with pytest.raises(ValueError, match="Unknown photo-z algorithm"):
            get_backend("not-a-real-algo")


class TestNormalizeAncilToRad:
    def test_maps_lephare_ancillaries_to_rad_columns(self):
        """Purpose: LePhare ancil keys fill the full RAD photo-z set."""
        n = 3
        ancil = {
            PHOTOZ_COLUMN_MAP[name]: np.arange(n, dtype=float) + i
            for i, name in enumerate(PHOTOZ_COLUMN_MAP)
        }
        result = normalize_ancil_to_rad(
            ancil, n_rows=n, algorithm_id="lephare"
        )

        assert result.n_rows == n
        assert result.algorithm_id == "lephare"
        for name in RAD_PHOTOZ_COLUMNS:
            assert name in result.columns
            assert result.capabilities[name] is True
            np.testing.assert_array_equal(
                result.get(name), ancil[PHOTOZ_COLUMN_MAP[name]]
            )

    def test_missing_ancil_keys_fill_nan_and_flag_capabilities(self):
        """Purpose: incomplete backends still emit RAD schema with NaNs."""
        n = 2
        ancil = {"Z_BEST": np.array([0.5, 1.2])}
        result = normalize_ancil_to_rad(ancil, n_rows=n, algorithm_id="stub")

        np.testing.assert_array_equal(result.get("photoz"), [0.5, 1.2])
        assert result.capabilities["photoz"] is True
        for name in CORE_RAD_PHOTOZ_COLUMNS:
            if name == "photoz":
                continue
            assert result.capabilities[name] is False
            assert np.all(np.isnan(result.get(name)))

    def test_empty_catalog_produces_zero_length_columns(self):
        """Purpose: empty catalogs keep zero-length RAD photo-z columns."""
        result = normalize_ancil_to_rad({}, n_rows=0, algorithm_id="lephare")
        assert result.n_rows == 0
        for name in RAD_PHOTOZ_COLUMNS:
            assert len(result.get(name)) == 0
