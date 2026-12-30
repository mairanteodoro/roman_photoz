"""BPZ (BPZlite) photo-z backend via RAIL."""

from __future__ import annotations

import os
import shutil
import tempfile
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional, Union

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.table import Table
from rail.core import DataStore

from roman_photoz.backends.base import (
    CORE_RAD_PHOTOZ_COLUMNS,
    RAD_PHOTOZ_COLUMNS,
    BackendResult,
    PhotoZBackend,
)
from roman_photoz.backends.normalize import empty_rad_columns
from roman_photoz.logger import logger
from roman_photoz.utils import get_roman_filter_list

DataStore.allow_overwrite = True

# Optional import so base installs without [bpz] still load the package.
try:
    from rail.estimation.algos.bpz_lite import BPZliteEstimator, BPZliteInformer
except ImportError:  # pragma: no cover - exercised when extra missing
    BPZliteEstimator = None  # type: ignore[misc, assignment]
    BPZliteInformer = None  # type: ignore[misc, assignment]

DEFAULT_BPZ_MODEL_FILENAME = "roman_bpz_model.pkl"
ROMAN_FILTER_STEMS = tuple(f.upper() for f in get_roman_filter_list(uppercase=False))


def _require_bpz() -> None:
    if BPZliteInformer is None or BPZliteEstimator is None:
        raise ImportError(
            "BPZ backend requires the optional 'bpz' extra. "
            "Install with: pip install 'roman_photoz[bpz]' "
            "(provides pz-rail-bpz)."
        )


def default_rail_bpz_data_path() -> Path:
    """Return RAIL's bundled BPZ example data directory (SEDs, priors, …)."""
    specs = find_spec("rail")
    if specs is None or not specs.submodule_search_locations:
        raise FileNotFoundError("Could not locate installed 'rail' package")
    for root in specs.submodule_search_locations:
        candidate = Path(root) / "examples_data" / "estimation_data" / "data"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "RAIL examples_data/estimation_data/data not found; is pz-rail installed?"
    )


def flux_njy_to_abmag(flux_njy: np.ndarray) -> np.ndarray:
    """Convert flux density in nJy to AB magnitude (NaN-safe)."""
    flux = np.asarray(flux_njy, dtype=float)
    out = np.full(flux.shape, np.nan, dtype=float)
    good = np.isfinite(flux) & (flux > 0)
    if not np.any(good):
        return out
    out[good] = (flux[good] * u.nJy).to_value(u.ABmag)
    return out


def fluxerr_njy_to_magerr(flux_njy: np.ndarray, fluxerr_njy: np.ndarray) -> np.ndarray:
    """Convert flux error in nJy to approximate AB magnitude error."""
    flux = np.asarray(flux_njy, dtype=float)
    ferr = np.asarray(fluxerr_njy, dtype=float)
    out = np.full(flux.shape, np.nan, dtype=float)
    good = np.isfinite(flux) & np.isfinite(ferr) & (flux > 0) & (ferr >= 0)
    # σ_m ≈ (2.5 / ln(10)) * σ_f / f
    out[good] = (2.5 / np.log(10.0)) * (ferr[good] / flux[good])
    return out


def ensure_roman_bpz_data_path(work_dir: Optional[str | Path] = None) -> Path:
    """
    Build a BPZDATAPATH tree with RAIL SEDs/priors plus Roman FILTER/*.res files.

    Layout mirrors RAIL's estimation_data/data so BPZlite can find templates while
    using Roman throughputs instead of LSST filters.
    """
    dest_root = Path(
        work_dir
        or os.environ.get("ROMAN_BPZ_DATA_PATH")
        or (Path(os.environ.get("LEPHAREWORK", tempfile.gettempdir())) / "roman_bpz_data")
    ).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    src_root = default_rail_bpz_data_path()
    # Copy SED templates, priors, and AB machinery once; keep FILTER custom.
    for name in ("SED", "AB", "prior_default", "CWWSB4.list", "CWWSB4_6.list"):
        src = src_root / name
        dest = dest_root / name
        if not src.exists():
            continue
        if src.is_dir():
            if not dest.exists():
                shutil.copytree(src, dest)
        else:
            if not dest.exists():
                shutil.copy2(src, dest)

    filter_dir = dest_root / "FILTER"
    filter_dir.mkdir(parents=True, exist_ok=True)
    _write_roman_filter_res_files(filter_dir)
    return dest_root


def _write_roman_filter_res_files(filter_dir: Path) -> list[str]:
    """
    Write Roman bandpasses as BPZ ``.res`` files (wavelength Å, throughput).

    Source: packaged Roman monochromatic effective-area spreadsheet used by
    :mod:`roman_photoz.create_roman_filters`.
    """
    xlsx = files("roman_photoz.data").joinpath("Roman_effarea_20210614.xlsx")
    df = pd.read_excel(xlsx, header=1, engine="openpyxl")
    wave_col = df.columns[0]
    stems: list[str] = []

    for col in df.columns[1:]:
        label = str(col).strip()
        # Keep imaging filters only (F062…F213); skip grism/prism columns.
        if not label.upper().startswith("F") or not label[1:].isdigit():
            continue
        stem = f"roman_{label.upper()}"
        stems.append(stem)
        out_path = filter_dir / f"{stem}.res"
        if out_path.exists():
            continue

        band = df[[wave_col, col]].copy()
        nonzero = np.flatnonzero(band[col].to_numpy(dtype=float) > 0)
        if len(nonzero) == 0:
            continue
        start = max(0, int(nonzero.min()) - 5)
        stop = min(len(band), int(nonzero.max()) + 6)
        band = band.iloc[start:stop]
        # Spreadsheet wavelength is microns → Angstrom for BPZ.
        wave_a = band[wave_col].to_numpy(dtype=float) * 1e4
        thr = band[col].to_numpy(dtype=float)
        with open(out_path, "w") as handle:
            handle.write(f"# Roman {label} filter (from Roman_effarea spreadsheet)\n")
            for w, t in zip(wave_a, thr, strict=True):
                handle.write(f"{w:.8f} {t:.8e}\n")
        logger.info(f"Wrote BPZ filter file {out_path}")

    if not stems:
        raise RuntimeError("Failed to derive any Roman BPZ filter files from spreadsheet")
    # Stable order matching get_roman_filter_list when possible.
    preferred = [f"roman_{s}" for s in ROMAN_FILTER_STEMS]
    ordered = [s for s in preferred if s in stems]
    ordered.extend(s for s in stems if s not in ordered)
    return ordered


class BpzBackend(PhotoZBackend):
    """
    RAIL BPZlite backend for Roman multiband catalogs.

    Catalog ingress still supplies flux/error columns in nJy (same as LePhare).
    This backend converts them to AB magnitudes for BPZlite and maps outputs to
    RAD photo-z columns (core set preferred; intervals from PDF quantiles).
    """

    id = "bpz"

    def __init__(
        self,
        config: Optional[Union[dict, str]] = None,
        model_filename: str = DEFAULT_BPZ_MODEL_FILENAME,
    ):
        _require_bpz()
        self.model_filename = model_filename
        self.config = self._load_config(config)
        self.inform_stage = None
        self._tempfile = None
        self._data_path = Path(
            self.config.get("bpz_data_path")
            or ensure_roman_bpz_data_path()
        )
        self._filter_list = list(
            self.config.get("filter_list")
            or _write_roman_filter_res_files(self._data_path / "FILTER")
        )

    @staticmethod
    def _load_config(config: Optional[Union[dict, str]]) -> dict:
        if config is None or config == "":
            return {}
        if isinstance(config, dict):
            return dict(config)
        if isinstance(config, str):
            import json

            with open(config) as handle:
                return json.load(handle)
        raise TypeError(f"Unsupported config type: {type(config)!r}")

    @property
    def informer_model_path(self) -> str:
        model_root = os.environ.get(
            "INFORMER_MODEL_PATH",
            os.environ.get("LEPHAREWORK", os.getcwd()),
        )
        path = Path(model_root)
        if path.suffix == ".pkl" or path.name == self.model_filename:
            return path.as_posix()
        return (path / self.model_filename).as_posix()

    @property
    def informer_model_exists(self) -> bool:
        if os.path.exists(self.informer_model_path):
            print(
                f"The informer model file {self.informer_model_path} exists. Using it..."
            )
            return True
        return False

    def describe_outputs(self) -> dict[str, bool]:
        # Core + sed available; 90/99 not filled in v1.
        caps = {name: False for name in RAD_PHOTOZ_COLUMNS}
        for name in (
            "photoz",
            "photoz_low68",
            "photoz_high68",
            "photoz_gof",
            "photoz_sed",
        ):
            caps[name] = True
        return caps

    def _mag_column_names(self, flux_cols: list[str]) -> tuple[list[str], list[str]]:
        mags = []
        errs = []
        for flux_col in flux_cols:
            # segment_f158_flux → mag_f158
            token = flux_col
            for prefix in ("segment_", "psf_", "kron_", "aperture_"):
                if token.startswith(prefix):
                    token = token[len(prefix) :]
                    break
            token = token.replace("_flux", "").replace("flux_", "")
            mags.append(f"mag_{token.lower()}")
            errs.append(f"mag_err_{token.lower()}")
        return mags, errs

    def _catalog_as_mags(
        self,
        catalog: Table,
        flux_cols: list[str],
        flux_err_cols: list[str],
    ) -> tuple[Table, list[str], list[str]]:
        """Return a BPZ-ready table with AB mag / magerr columns."""
        mag_cols, mag_err_cols = self._mag_column_names(flux_cols)
        out = catalog.copy()
        for flux_col, flux_err_col, mag_col, mag_err_col in zip(
            flux_cols, flux_err_cols, mag_cols, mag_err_cols, strict=True
        ):
            flux = np.asarray(out[flux_col], dtype=float)
            ferr = np.asarray(out[flux_err_col], dtype=float)
            out[mag_col] = flux_njy_to_abmag(flux)
            out[mag_err_col] = fluxerr_njy_to_magerr(flux, ferr)
        return out, mag_cols, mag_err_cols

    def inform(
        self,
        catalog: Table,
        flux_cols: list[str],
        flux_err_cols: list[str],
        *,
        config: Optional[dict] = None,
    ) -> Any:
        _require_bpz()
        cfg = {**self.config, **(config or {})}
        mag_table, mag_cols, mag_err_cols = self._catalog_as_mags(
            catalog, flux_cols, flux_err_cols
        )
        ensure_roman_bpz_data_path(self._data_path)

        zmin = float(cfg.get("zmin", 0.0))
        zmax = float(cfg.get("zmax", 4.0))
        nzbins = int(cfg.get("nzbins", 401))

        mag_limits = cfg.get("mag_limits") or {band: 28.0 for band in mag_cols}
        n_bands = len(mag_cols)
        # Informer accepts zp_offsets; zp_errors is estimator-only.
        zp_offsets = list(cfg.get("zp_offsets") or [0.0] * n_bands)
        self.inform_stage = BPZliteInformer.make_stage(
            name="inform_roman_bpz",
            model=self.informer_model_path,
            hdf5_groupname="",
            bands=mag_cols,
            err_bands=mag_err_cols,
            ref_band=mag_cols[len(mag_cols) // 2],
            mag_limits=mag_limits,
            zp_offsets=zp_offsets,
            zmin=zmin,
            zmax=zmax,
            nzbins=nzbins,
            output_hdfn=bool(cfg.get("output_hdfn", True)),
            spectra_file=cfg.get("spectra_file", "CWWSB4.list"),
            bpz_ref_data_path=str(self._data_path),
        )
        self.inform_stage.inform(mag_table)
        return self.inform_stage.get_handle("model")

    def estimate(
        self,
        catalog: Table,
        flux_cols: list[str],
        flux_err_cols: list[str],
        *,
        model_ref: Any = None,
        config: Optional[dict] = None,
    ) -> BackendResult:
        _require_bpz()
        cfg = {**self.config, **(config or {})}
        mag_table, mag_cols, mag_err_cols = self._catalog_as_mags(
            catalog, flux_cols, flux_err_cols
        )
        ensure_roman_bpz_data_path(self._data_path)

        if model_ref is not None:
            model = model_ref
        elif self.informer_model_exists:
            model = self.informer_model_path
        elif self.inform_stage is not None:
            model = self.inform_stage.get_handle("model")
        else:
            raise FileNotFoundError(
                f"BPZ informer model not found at {self.informer_model_path}. "
                "Run inform() or roman-photoz --setup --algorithm bpz first."
            )

        tf = tempfile.NamedTemporaryFile(
            prefix="output_estimate_bpz", suffix=".hdf5", delete=True, dir="."
        )
        self._tempfile = tf
        stagename = os.path.basename(os.path.splitext(tf.name)[0])[7:]

        # filter_list length must match bands; trim/pad against available stems.
        filter_list = list(self._filter_list)
        if len(filter_list) < len(mag_cols):
            raise ValueError(
                f"BPZ filter_list has {len(filter_list)} entries but catalog "
                f"has {len(mag_cols)} bands"
            )
        filter_list = filter_list[: len(mag_cols)]

        mag_limits = cfg.get("mag_limits") or {band: 28.0 for band in mag_cols}
        n_bands = len(mag_cols)
        zp_offsets = list(cfg.get("zp_offsets") or [0.0] * n_bands)
        zp_errors = list(cfg.get("zp_errors") or [0.1] * n_bands)
        estimate_bpz = BPZliteEstimator.make_stage(
            name=stagename,
            model=model,
            hdf5_groupname="",
            bands=mag_cols,
            err_bands=mag_err_cols,
            ref_band=mag_cols[len(mag_cols) // 2],
            mag_limits=mag_limits,
            zp_offsets=zp_offsets,
            zp_errors=zp_errors,
            filter_list=filter_list,
            spectra_file=cfg.get("spectra_file", "CWWSB4.list"),
            dz=float(cfg.get("dz", 0.01)),
            zmin=float(cfg.get("zmin", 0.0)),
            zmax=float(cfg.get("zmax", 4.0)),
            bpz_ref_data_path=str(self._data_path),
        )
        estimated = estimate_bpz.estimate(mag_table)
        return self._to_backend_result(estimated, n_rows=len(catalog))

    def _to_backend_result(self, estimated: Any, n_rows: int) -> BackendResult:
        """Map BPZlite QP ensemble + ancillaries onto RAD columns."""
        columns = empty_rad_columns(n_rows)
        capabilities = {name: False for name in RAD_PHOTOZ_COLUMNS}

        if estimated is None or n_rows == 0:
            return BackendResult(
                columns=columns,
                n_rows=n_rows,
                algorithm_id=self.id,
                raw=estimated,
                capabilities=capabilities,
            )

        ens = estimated.data
        ancil = getattr(ens, "ancil", {}) or {}

        if "zmode" in ancil:
            columns["photoz"] = np.asarray(ancil["zmode"], dtype=float).reshape(-1)
            capabilities["photoz"] = True
        elif "zmean" in ancil:
            columns["photoz"] = np.asarray(ancil["zmean"], dtype=float).reshape(-1)
            capabilities["photoz"] = True

        # 68% interval from PDF quantiles when available (no full qp writeout).
        if hasattr(ens, "ppf"):
            try:
                low = np.asarray(ens.ppf(0.16), dtype=float).reshape(-1)
                high = np.asarray(ens.ppf(0.84), dtype=float).reshape(-1)
                columns["photoz_low68"] = low
                columns["photoz_high68"] = high
                capabilities["photoz_low68"] = True
                capabilities["photoz_high68"] = True
            except Exception as exc:  # pragma: no cover - defensive
                logger.info(f"BPZ PDF quantiles unavailable: {exc}")

        # BPZ does not provide chi2-like gof; use todds (odds) as quality proxy.
        if "todds" in ancil:
            columns["photoz_gof"] = np.asarray(ancil["todds"], dtype=float).reshape(-1)
            capabilities["photoz_gof"] = True

        if "tb" in ancil:
            columns["photoz_sed"] = np.asarray(ancil["tb"], dtype=float).reshape(-1)
            capabilities["photoz_sed"] = True

        missing_core = [
            name for name in CORE_RAD_PHOTOZ_COLUMNS if not capabilities.get(name)
        ]
        if missing_core:
            logger.info(
                f"BPZ backend left core RAD columns unfilled: {missing_core} (NaN)."
            )

        return BackendResult(
            columns=columns,
            n_rows=n_rows,
            algorithm_id=self.id,
            raw=estimated,
            capabilities=capabilities,
        )
