"""LePhare photo-z backend via RAIL LephareInformer / LephareEstimator."""

from __future__ import annotations

import os
import pickle
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import Any, Optional, Union

import lephare as lp
import numpy as np
from astropy.table import Table
from rail.core import DataStore
from rail.estimation.algos.lephare import LephareEstimator, LephareInformer

from roman_photoz.backends.base import BackendResult, PhotoZBackend
from roman_photoz.backends.normalize import PHOTOZ_COLUMN_MAP, normalize_ancil_to_rad
from roman_photoz.default_config_file import default_roman_config
from roman_photoz.utils import read_output_keys

DataStore.allow_overwrite = True

LEPHAREDIR = Path(os.environ.get("LEPHAREDIR", lp.LEPHAREDIR))
LEPHAREWORK = os.environ.get("LEPHAREWORK", (LEPHAREDIR / "work").as_posix())
INFORMER_STAGE_NAME = "inform_roman"

DEFAULT_OUTPUT_KEYWORDS = str(
    files("roman_photoz" + ".data") / "default_roman_output.para"
)


def get_informer_run_dir(lepharework: Optional[str] = None) -> str:
    """
    Return the LePhare informer run directory for the current work tree.

    RAIL's LephareInformer writes intermediate libraries under
    ``dirname(LEPHAREWORK)/inform_roman``. Estimation must use that same
    local path rather than any absolute ``run_dir`` baked into a relocated
    model pickle.
    """
    work_dir = lepharework or os.environ.get("LEPHAREWORK", LEPHAREWORK)
    return str(Path(work_dir).resolve().parent / INFORMER_STAGE_NAME)


def _make_model_portable(model: dict, run_dir: str) -> dict:
    """
    Rewrite absolute paths stored in a LePhare model so it can be relocated.

    Parameters
    ----------
    model : dict
        Model dictionary loaded from ``roman_model.pkl``.
    run_dir : str
        Local informer run directory that should replace any baked-in path.
        ``FILTER_REP`` is rewritten to ``$run_dir/filt`` because setup keeps
        the compiled filter files there (and trims ``LEPHAREDIR/filt`` away).

    Returns
    -------
    dict
        Updated model dictionary.
    """
    portable = dict(model)
    portable["run_dir"] = run_dir

    lephare_config = portable.get("lephare_config") or portable.get("config")
    if isinstance(lephare_config, dict):
        portable_config = dict(lephare_config)
        portable_config["FILTER_REP"] = str(Path(run_dir) / "filt")
        # Always use the package PARA_OUT so relocated installs do not depend
        # on the absolute source path captured during --setup.
        portable_config["PARA_OUT"] = DEFAULT_OUTPUT_KEYWORDS
        portable["lephare_config"] = portable_config
        portable["config"] = portable_config

    return portable


def load_portable_informer_model(
    model_path: str,
    run_dir: Optional[str] = None,
) -> dict:
    """
    Load an informer model pickle and rewrite non-portable absolute paths.

    Purpose: allow prebuilt ``roman_model.pkl`` assets to be copied to a new
    machine/directory (for example AWS) without retaining the original host
    paths for ``run_dir``, ``FILTER_REP``, or ``PARA_OUT``.
    """
    with open(model_path, "rb") as handle:
        model = pickle.load(handle)

    if not isinstance(model, dict):
        raise TypeError(
            f"Expected informer model at {model_path} to be a dict, got {type(model)!r}"
        )

    resolved_run_dir = run_dir or get_informer_run_dir()
    return _make_model_portable(model, run_dir=resolved_run_dir)


def resolve_informer_model_path(
    model_filename: str = "roman_model.pkl",
) -> str:
    """
    Resolve path to the informer model file.

    ``INFORMER_MODEL_PATH`` may be either the model file itself or the
    directory containing it. When unset, ``LEPHAREWORK`` is used as the
    model directory.
    """
    informer_path = os.environ.get(
        "INFORMER_MODEL_PATH", os.environ.get("LEPHAREWORK", "")
    )
    path = Path(informer_path)
    if path.suffix == ".pkl" or path.name == model_filename:
        return path.as_posix()
    return (path / model_filename).as_posix()


class LephareBackend(PhotoZBackend):
    """RAIL-backed LePhare implementation (default production algorithm)."""

    id = "lephare"

    def __init__(
        self,
        config: Optional[Union[dict, str]] = None,
        model_filename: str = "roman_model.pkl",
    ):
        self.model_filename = model_filename
        self.config = self._load_config(config)
        self.default_roman_output_keys = read_output_keys(DEFAULT_OUTPUT_KEYWORDS)
        self.inform_stage = None
        self._tempfile = None  # keep estimate HDF5 temp file alive

    @staticmethod
    def _load_config(config: Optional[Union[dict, str]]) -> dict:
        if config is None or config == "":
            return default_roman_config
        if isinstance(config, dict):
            return config
        if isinstance(config, str):
            import json

            with open(config) as f:
                return json.load(f)
        raise TypeError(f"Unsupported config type: {type(config)!r}")

    @property
    def informer_model_path(self) -> str:
        return resolve_informer_model_path(self.model_filename)

    @property
    def informer_run_dir(self) -> str:
        return get_informer_run_dir()

    @property
    def informer_model_exists(self) -> bool:
        if os.path.exists(self.informer_model_path):
            print(
                f"The informer model file {self.informer_model_path} exists. Using it..."
            )
            return True
        return False

    def describe_outputs(self) -> dict[str, bool]:
        # LePhare fills the full RAD set via PHOTOZ_COLUMN_MAP.
        return {rad: True for rad in PHOTOZ_COLUMN_MAP}

    def inform(
        self,
        catalog: Table,
        flux_cols: list[str],
        flux_err_cols: list[str],
        *,
        config: Optional[dict] = None,
    ) -> Any:
        """Create the informer stage and build the SED library / model pickle."""
        cfg = config or self.config

        z_grid = cfg["Z_STEP"].split(",")
        zstep = float(z_grid[0])
        zmin = float(z_grid[1])
        zmax = float(z_grid[2])
        nzbins = (zmax - zmin) / zstep

        star_overrides: dict = {}
        gal_overrides = {
            "MOD_EXTINC": "18,26,26,33,26,33,26,33",
            "EXTINC_LAW": (
                "SMC_prevot.dat,SB_calzetti.dat,"
                "SB_calzetti_bump1.dat,SB_calzetti_bump2.dat"
            ),
            "EM_LINES": "EMP_UV",
            "EM_DISPERSION": "0.5,1.,1.5",
        }
        qso_overrides = {
            "MOD_EXTINC": "0,1000",
            "EB_V": "0.,0.1,0.2,0.3",
            "EXTINC_LAW": "SB_calzetti.dat",
        }

        lephare_stage_config = {f"lephare.{k}": v for k, v in cfg.items()}
        star_stage_config = {f"star.{k}": v for k, v in star_overrides.items()}
        gal_stage_config = {f"gal.{k}": v for k, v in gal_overrides.items()}
        qso_stage_config = {f"qso.{k}": v for k, v in qso_overrides.items()}

        self.inform_stage = LephareInformer.make_stage(
            name=INFORMER_STAGE_NAME,
            nondetect_val=np.nan,
            model=self.informer_model_path,
            hdf5_groupname="",
            bands=flux_cols,
            err_bands=flux_err_cols,
            ref_band=flux_cols[0],
            zmin=zmin,
            zmax=zmax,
            nzbins=nzbins,
            **lephare_stage_config,
            **star_stage_config,
            **gal_stage_config,
            **qso_stage_config,
        )
        self.inform_stage.inform(catalog)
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
        """Run LephareEstimator and normalize ancillaries to RAD columns."""
        cfg = config or self.config

        if model_ref is not None:
            model = model_ref
        elif self.informer_model_exists:
            model = load_portable_informer_model(
                self.informer_model_path,
                run_dir=self.informer_run_dir,
            )
        elif self.inform_stage is not None:
            model = self.inform_stage.get_handle("model")
        else:
            raise FileNotFoundError(
                f"LePhare informer model not found at {self.informer_model_path} "
                "and no in-memory inform stage is available. Run inform() or --setup."
            )

        tf = tempfile.NamedTemporaryFile(
            prefix="output_estimate_lephare", suffix=".hdf5", delete=True, dir="."
        )
        self._tempfile = tf
        stagename = os.path.basename(os.path.splitext(tf.name)[0])[7:]
        estimate_lephare = LephareEstimator.make_stage(
            name=stagename,
            nondetect_val=np.nan,
            model=model,
            hdf5_groupname="",
            aliases=dict(input="test_data", output="lephare_estim"),
            bands=flux_cols,
            err_bands=flux_err_cols,
            ref_band=flux_cols[0],
            output_keys=self.default_roman_output_keys,
            use_inform_offsets=False,
            run_dir=self.informer_run_dir,
            **{f"lephare.{k}": v for k, v in cfg.items()},
        )

        estimated = estimate_lephare.estimate(catalog)
        n_rows = len(catalog)
        ancil = estimated.data.ancil if estimated is not None else {}
        return normalize_ancil_to_rad(
            ancil,
            n_rows=n_rows,
            algorithm_id=self.id,
            column_map=PHOTOZ_COLUMN_MAP,
            raw=estimated,
        )
