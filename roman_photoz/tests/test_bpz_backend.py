"""Tests for the BPZ (BPZlite) photo-z backend.

Purpose: verify flux→mag conversion, Roman filter packaging, registry wiring,
and a small end-to-end BPZ estimate that writes core RAD photo-z columns.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from roman_photoz.backends import available_algorithms, get_backend
from roman_photoz.backends.base import CORE_RAD_PHOTOZ_COLUMNS, RAD_PHOTOZ_COLUMNS

bpz = pytest.importorskip("rail.estimation.algos.bpz_lite")

from roman_photoz.backends.bpz import (  # noqa: E402
    BpzBackend,
    ensure_roman_bpz_data_path,
    flux_njy_to_abmag,
    fluxerr_njy_to_magerr,
)


@pytest.fixture
def roman_flux_catalog():
    """Tiny Roman-like multiband flux catalog in nJy."""
    filters = ["f062", "f087", "f106", "f129", "f158", "f184", "f146", "f213"]
    n = 4
    rng = np.random.default_rng(42)
    data = {}
    flux_cols = []
    flux_err_cols = []
    for f in filters:
        flux_col = f"segment_{f}_flux"
        err_col = f"segment_{f}_flux_err"
        # ~20–23 AB → nJy
        mags = rng.uniform(20.0, 23.0, n)
        flux = 10 ** (-0.4 * (mags - 31.4))
        data[flux_col] = flux
        data[err_col] = 0.05 * flux
        flux_cols.append(flux_col)
        flux_err_cols.append(err_col)
    data["label"] = np.arange(n)
    return Table(data), flux_cols, flux_err_cols


class TestBpzHelpers:
    def test_flux_to_mag_roundtrip_scale(self):
        """Purpose: nJy→AB conversion matches the 31.4 zeropoint convention."""
        flux = np.array([10 ** (-0.4 * (22.0 - 31.4))])
        mag = flux_njy_to_abmag(flux)
        assert mag[0] == pytest.approx(22.0, rel=1e-6)

    def test_fluxerr_to_magerr(self):
        """Purpose: magnitude errors follow σ_m ≈ 2.5/ln(10) * σ_f/f."""
        flux = np.array([100.0])
        ferr = np.array([10.0])
        merr = fluxerr_njy_to_magerr(flux, ferr)
        assert merr[0] == pytest.approx((2.5 / np.log(10.0)) * 0.1, rel=1e-6)

    def test_ensure_roman_bpz_data_path_writes_filters(self, tmp_path):
        """Purpose: Roman FILTER/*.res files are staged for BPZDATAPATH."""
        root = ensure_roman_bpz_data_path(tmp_path / "bpz_data")
        filt = root / "FILTER"
        assert filt.is_dir()
        res_files = list(filt.glob("roman_F*.res"))
        assert len(res_files) >= 7
        assert (root / "CWWSB4.list").exists() or (root / "SED").exists()


class TestBpzRegistry:
    def test_bpz_is_registered(self):
        """Purpose: --algorithm bpz resolves once pz-rail-bpz is installed."""
        assert "bpz" in available_algorithms()
        backend = get_backend("bpz", model_filename="roman_bpz_model.pkl")
        assert isinstance(backend, BpzBackend)
        assert backend.id == "bpz"


class TestBpzEstimate:
    def test_bpz_estimate_fills_core_rad_columns(self, roman_flux_catalog, tmp_path, monkeypatch):
        """Purpose: BPZ vertical slice returns core RAD photo-z columns.

        Runs BPZlite inform+estimate on a tiny Roman-like flux catalog and
        checks photoz / 68% bounds / gof presence (not science accuracy).
        """
        catalog, flux_cols, flux_err_cols = roman_flux_catalog
        monkeypatch.setenv("LEPHAREWORK", str(tmp_path / "work"))
        monkeypatch.setenv("INFORMER_MODEL_PATH", str(tmp_path / "work"))
        (tmp_path / "work").mkdir()

        data_path = ensure_roman_bpz_data_path(tmp_path / "roman_bpz_data")
        backend = BpzBackend(
            config={"bpz_data_path": str(data_path), "zmax": 3.0, "nzbins": 151},
            model_filename="roman_bpz_model.pkl",
        )
        backend.inform(catalog, flux_cols, flux_err_cols)
        result = backend.estimate(catalog, flux_cols, flux_err_cols)

        assert result.algorithm_id == "bpz"
        assert result.n_rows == len(catalog)
        for name in RAD_PHOTOZ_COLUMNS:
            assert name in result.columns
            assert len(result.columns[name]) == len(catalog)

        for name in CORE_RAD_PHOTOZ_COLUMNS:
            assert result.capabilities.get(name) is True, name
            assert np.all(np.isfinite(result.get(name))), name

        # Point estimates should be inside a broad physical redshift range.
        assert np.all(result.get("photoz") >= 0.0)
        assert np.all(result.get("photoz") < 5.0)
