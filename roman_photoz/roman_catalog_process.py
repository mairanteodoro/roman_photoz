"""Process Roman multiband catalogs through a pluggable photo-z backend."""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
from collections import OrderedDict
from typing import Optional, Union

import astropy.table
import numpy as np
from asdf import AsdfFile
from astropy.table import Table
from roman_datamodels import datamodels

from roman_photoz.backends import (
    DEFAULT_ALGORITHM,
    DEFAULT_OUTPUT_KEYWORDS,
    LEPHAREDIR,
    LEPHAREWORK,
    PHOTOZ_COLUMN_MAP,
    BackendResult,
    available_algorithms,
    get_backend,
    get_informer_run_dir,
    load_portable_informer_model,
)
from roman_photoz.backends.lephare import LephareBackend
from roman_photoz.default_config_file import default_roman_config
from roman_photoz.logger import logger
from roman_photoz.roman_catalog_handler import RomanCatalogHandler

try:
    from roman_photoz.backends.bpz import DEFAULT_BPZ_MODEL_FILENAME
except ImportError:  # pragma: no cover
    DEFAULT_BPZ_MODEL_FILENAME = "roman_bpz_model.pkl"

# Re-export symbols historically imported from this module.
__all__ = [
    "DEFAULT_OUTPUT_KEYWORDS",
    "LEPHAREDIR",
    "LEPHAREWORK",
    "PHOTOZ_COLUMN_MAP",
    "RomanCatalogProcess",
    "get_informer_run_dir",
    "load_portable_informer_model",
    "main",
    "run_setup",
]


class RomanCatalogProcess:
    """
    Process a Roman Telescope multiband catalog via a photo-z backend.

    Catalog ingress and RAD writeout are algorithm-agnostic. Algorithm-specific
    work (inform / estimate) is delegated to a PhotoZBackend implementation
    selected by ``algorithm`` (default: ``lephare``).
    """

    def __init__(
        self,
        config_filename: Union[dict, str] = "",
        model_filename: str = "roman_model.pkl",
        algorithm: str = DEFAULT_ALGORITHM,
    ):
        """
        Parameters
        ----------
        config_filename :
            Path to a JSON config file, a config dict, or empty for defaults.
        model_filename :
            Backend model filename (LePhare pickle name by default).
        algorithm :
            Registered backend id (``lephare`` default; ``bpz`` in Phase 3).
        """
        self.data: dict = OrderedDict()
        self.algorithm = (algorithm or DEFAULT_ALGORITHM).lower()
        # BPZ uses its own default model pickle name unless the caller overrides.
        if (
            self.algorithm == "bpz"
            and model_filename == "roman_model.pkl"
        ):
            model_filename = DEFAULT_BPZ_MODEL_FILENAME
        self.model_filename = model_filename
        # LePhare-specific default_roman_config is only applied for lephare.
        if self.algorithm == "lephare":
            backend_config: Union[dict, str, None] = (
                config_filename if config_filename != "" else None
            )
        else:
            backend_config = (
                config_filename
                if isinstance(config_filename, dict)
                or (isinstance(config_filename, str) and config_filename)
                else None
            )
        self.backend = get_backend(
            self.algorithm,
            config=backend_config,
            model_filename=model_filename,
        )
        # Mirror config on the process for backward-compatible tests/callers.
        self.config = getattr(self.backend, "config", default_roman_config)

        self.flux_cols: list = []
        self.flux_err_cols: list = []
        self.inform_stage = None
        self.estimated: Optional[BackendResult] = None

        self.input_filename = None
        self.output_filename = None
        self.output_format = None

    def _get_data(
        self,
        input_filename,
        fit_colname: str = "segment_{}_flux",
        fit_err_colname: str = "segment_{}_flux_err",
    ) -> Table:
        """Fetch the data from the input file (algorithm-agnostic ingress)."""
        logger.info(f"Reading catalog from {input_filename}")

        handler = RomanCatalogHandler(
            input_filename, fit_colname=fit_colname, fit_err_colname=fit_err_colname
        )

        self.flux_cols = [
            fit_colname.format(filter_id) for filter_id in handler.filter_names
        ]
        self.flux_err_cols = [
            fit_err_colname.format(filter_id) for filter_id in handler.filter_names
        ]

        return Table(handler.catalog)

    def _create_informer_stage(self):
        """
        Build the backend model / SED library.

        Kept as a process method so existing unit tests can patch it.
        """
        model_ref = self.backend.inform(
            self.data,
            self.flux_cols,
            self.flux_err_cols,
            config=self.config,
        )
        self.inform_stage = getattr(self.backend, "inform_stage", None)
        return model_ref

    def _create_estimator_stage(self):
        """
        Run backend estimation and store a BackendResult.

        Kept as a process method so existing unit tests can patch it.
        """
        self.estimated = self.backend.estimate(
            self.data,
            self.flux_cols,
            self.flux_err_cols,
            config=self.config,
        )
        # Keep tempfile alive for LePhare backend (HDF5 estimate handle).
        if hasattr(self.backend, "_tempfile"):
            self.tempfile = self.backend._tempfile
        return self.estimated

    def _save_results(self):
        """Save the results to the specified output file."""
        if self.output_filename is None:
            logger.info("No output filename provided. Updating input file in place.")
            self._update_input(self.input_filename, save_results=True)
            self.output_filename = self.input_filename
        elif self.output_filename is not None and self.output_format.lower() in [
            "parquet",
            "asdf",
        ]:
            if self.estimated is not None or len(self.data) == 0:
                self._update_input(self.input_filename, save_results=False)
            else:
                logger.error("No results to save")
                raise ValueError("No results to save.")

            if self.output_format.lower() == "parquet":
                import pyarrow.parquet as pq

                pq.write_table(self.results, self.output_filename)
            elif self.output_format.lower() == "asdf":
                tree = {"roman_photoz_results": self.results.to_pydict()}
                with AsdfFile(tree) as af:
                    af.write_to(self.output_filename)
        else:
            logger.error(
                f"Unsupported output format: {self.output_format}. "
                "Supported formats are 'parquet' and 'asdf'."
            )
            raise ValueError(
                f"Unsupported output format: {self.output_format}. "
                "Supported formats are 'parquet' and 'asdf'."
            )
        logger.info(f"Results saved to {self.output_filename}.")

    def _update_input(self, input_filename, save_results=False):
        """Attach RAD photo-z columns from the backend result onto the catalog."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        tab = pq.read_table(input_filename)
        tab_astro = Table.read(input_filename)
        meta = dict(tab.schema.metadata)

        catalog_model = datamodels.MultibandSourceCatalogModel()

        for rad_name in PHOTOZ_COLUMN_MAP:
            col_def = catalog_model.get_column_definition(rad_name)
            description = col_def.get("description", "")

            if self.estimated is not None:
                values = self.estimated.get(rad_name)
            else:
                values = np.array([], dtype=np.float64)

            arr = pa.array(values)
            field = pa.field(rad_name, arr.type, metadata={"description": description})

            if rad_name not in tab.column_names:
                tab = tab.append_column(field, arr)
            else:
                tab = tab.set_column(tab.schema.get_field_index(rad_name), field, arr)

            tab_astro[rad_name] = values
            tab_astro[rad_name].info.description = description

            logger.info(
                f"Applied RAD schema metadata to column '{rad_name}': "
                f"description={description}"
            )

        extra_astropy_metadata = astropy.table.meta.get_yaml_from_table(tab_astro)
        meta[b"table_meta_yaml"] = "\n".join(extra_astropy_metadata).encode("utf-8")
        self.results = tab.replace_schema_metadata(meta)
        if save_results:
            pq.write_table(self.results, self.input_filename)

    def process(
        self,
        input_filename,
        output_filename: Optional[str] = None,
        output_format: str = "parquet",
        fit_colname: str = "segment_{}_flux",
        fit_err_colname: str = "segment_{}_flux_err",
    ):
        """
        Process the Roman catalog data.

        Parameters
        ----------
        input_filename :
            Name of the input file.
        output_filename :
            Name of the output file. If None, update the input file in place.
        output_format :
            ``parquet`` (default) or ``asdf``.
        fit_colname, fit_err_colname :
            Templates for flux / error column names.
        """
        self.input_filename = input_filename
        if output_filename is not None:
            self.output_filename = output_filename
            self.output_format = output_format

        self.data = self._get_data(
            input_filename=self.input_filename,
            fit_colname=fit_colname,
            fit_err_colname=fit_err_colname,
        )

        if len(self.data) == 0:
            logger.info(
                f"Input catalog '{self.input_filename}' contains 0 sources. "
                "Skipping estimator stage and writing empty photo-z columns."
            )
            self.estimated = None
            self._save_results()
            return

        if not self.informer_model_exists:
            print(
                "Warning: The informer model file does not exist. Creating a new one..."
            )
            self._create_informer_stage()
        self._create_estimator_stage()

        self._save_results()

    @property
    def informer_model_exists(self):
        """True if the backend's on-disk model file exists."""
        exists = getattr(self.backend, "informer_model_exists", None)
        if exists is not None:
            return bool(exists)
        # Non-LePhare backends may not use a pickle model yet.
        return True

    @property
    def informer_run_dir(self):
        """Local LePhare informer run directory (LePhare backend only)."""
        run_dir = getattr(self.backend, "informer_run_dir", None)
        if run_dir is not None:
            return run_dir
        return get_informer_run_dir()

    @property
    def informer_model_path(self):
        """Path to the informer model file used by the active backend."""
        path = getattr(self.backend, "informer_model_path", None)
        if path is not None:
            return path
        return self.model_filename


def _get_parser():
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Process Roman catalog data.")
    parser.add_argument(
        "--setup",
        action="store_true",
        help=(
            "Bootstrap the LePhare data/model needed to run roman-photoz: "
            "download the LePhare auxiliary data, create a simulated catalog, "
            "build the informer model, trim LEPHAREDIR to estimator "
            "essentials, and verify the required artifacts are present. "
            "All other arguments below are ignored when --setup is used."
        ),
    )
    parser.add_argument(
        "--nobj",
        type=int,
        default=1000,
        help="Number of objects in the simulated catalog used by --setup (default: 1000).",
    )
    parser.add_argument(
        "--simulated-catalog-filename",
        type=str,
        default="roman_photoz_simulated_catalog.parquet",
        help=(
            "Simulated catalog filename used by --setup "
            "(default: roman_photoz_simulated_catalog.parquet)."
        ),
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default=DEFAULT_ALGORITHM,
        choices=available_algorithms() or [DEFAULT_ALGORITHM],
        help=(
            f"Photo-z algorithm backend to use (default: {DEFAULT_ALGORITHM}). "
            f"Available: {', '.join(available_algorithms())}."
        ),
    )
    parser.add_argument(
        "--config-filename",
        type=str,
        default="",
        help="Path to the configuration file (default: use default Roman config).",
        required=False,
    )
    parser.add_argument(
        "--model-filename",
        type=str,
        default="roman_model.pkl",
        help="Name of the pickle model file (default: roman_model.pkl).",
        required=False,
    )
    parser.add_argument(
        "--input-filename",
        type=str,
        help="Input catalog filename",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        default="parquet",
        help=(
            'Format in which to save the results. Supported formats are '
            '"parquet" (default) and "asdf".'
        ),
    )
    parser.add_argument(
        "--output-filename",
        type=str,
        default=None,
        help="Output filename (default: None).  If None, update input filename in place.",
    )
    parser.add_argument(
        "--fit-colname",
        type=str,
        default="segment_{}_flux",
        help=(
            "Template for the column name to be used for fitting fluxes/mags. "
            "It should contain a pair of curly braces as a placeholder for the "
            "filter ID, e.g., 'segment_{}_flux'."
        ),
    )
    parser.add_argument(
        "--fit-err-colname",
        type=str,
        default="segment_{}_flux_err",
        help=(
            "Template for the column name containing the error corresponding to "
            "fit_colname. It should contain a pair of curly braces as a placeholder "
            "for the filter ID, e.g., 'segment_{}_flux_err'."
        ),
    )
    return parser


def run_setup(
    nobj: int = 1000,
    simulated_catalog_filename: str = "roman_photoz_simulated_catalog.parquet",
):
    """
    Bootstrap the LePhare data/model needed to run roman-photoz.

    Uses the ``LEPHAREDIR`` and ``LEPHAREWORK`` environment variables to
    determine where to store the LePhare data and work directories. If they
    are not set, ``lephare`` falls back to its own default cache directories
    under ``~/Library/Caches/lephare`` (or the platform equivalent) and
    prints a notice to that effect; set these variables explicitly beforehand
    if you want to control where the LePhare data/model files are stored.
    It then:

    1. Downloads the LePhare auxiliary data required by the Roman config.
    2. Creates a simulated catalog and the Roman filter files (kept afterward
       so it can be reused directly as an input catalog; it will already
       contain the redshift-estimate columns added by step 3 below).
    3. Builds the informer model (removing any stale model/run directory first).
    4. Trims ``LEPHAREDIR`` down to the files needed by the estimator.
    5. Verifies that the required artifacts are present.

    Parameters
    ----------
    nobj : int, optional
        Number of objects in the simulated catalog (default: 1000).
    simulated_catalog_filename : str, optional
        Filename for the simulated catalog
        (default: roman_photoz_simulated_catalog.parquet).

    Raises
    ------
    RuntimeError
        If the required artifacts are missing after setup completes.
    """
    from lephare.data_retrieval import get_auxiliary_data

    from roman_photoz.create_simulated_catalog import SimulatedCatalog

    lepharedir = os.environ.get("LEPHAREDIR", str(LEPHAREDIR))
    lepharework = os.environ.get("LEPHAREWORK", LEPHAREWORK)

    os.makedirs(lepharedir, exist_ok=True)
    os.makedirs(lepharework, exist_ok=True)

    logger.info("Downloading LePhare auxiliary data...")
    get_auxiliary_data(
        lephare_dir=lepharedir,
        keymap=default_roman_config,
        additional_files=[
            "examples/COSMOS_MOD.list",  # needed for the simulated catalog
        ],
    )
    logger.info("Auxiliary data download complete.")

    logger.info("Creating simulated catalog and Roman filter files...")
    SimulatedCatalog(nobj=nobj).process(
        output_path=lepharework,
        output_filename=simulated_catalog_filename,
    )
    catalog_path = os.path.join(lepharework, simulated_catalog_filename)
    logger.info(f"Simulated catalog: {catalog_path}")

    # Remove stale informer artifacts to ensure a clean build. The model
    # pickle stores an absolute run_dir path from the original informer run;
    # if it's stale, the estimator will look in the wrong place unless the
    # runtime path rewrite in load_portable_informer_model() is used.
    model_pickle = os.path.join(lepharework, "roman_model.pkl")
    if os.path.exists(model_pickle):
        logger.info(f"Removing stale model pickle: {model_pickle}")
        os.remove(model_pickle)
    # LephareInformer creates its run directory at $LEPHAREWORK/../inform_roman
    informer_run_dir = get_informer_run_dir(lepharework)
    if os.path.isdir(informer_run_dir):
        logger.info(f"Removing stale informer run directory: {informer_run_dir}")
        shutil.rmtree(informer_run_dir)

    logger.info("Running informer + estimator stage...")
    RomanCatalogProcess(algorithm=LephareBackend.id).process(
        input_filename=catalog_path
    )
    logger.info(f"Model written to: {model_pickle}")

    # Rewrite absolute host paths in the published model so the three-tree
    # package (lephare_data, lephare_work, inform_roman) can be relocated.
    if os.path.exists(model_pickle):
        portable_model = load_portable_informer_model(
            model_pickle,
            run_dir=informer_run_dir,
        )
        with open(model_pickle, "wb") as handle:
            pickle.dump(portable_model, handle)
        logger.info(
            "Rewrote absolute paths in model pickle for relocatable packaging "
            f"(run_dir={informer_run_dir})."
        )

    logger.info("Removing intermediate files...")
    log_path = os.path.join(lepharework, "roman_photoz.log")
    if os.path.exists(log_path):
        os.remove(log_path)

    logger.info(
        "Cleaning up LEPHAREDIR (keeping only opa/, ext/, vega/, alloutputkeys.txt)..."
    )
    keep = {"opa", "ext", "vega", "alloutputkeys.txt"}
    for entry in os.listdir(lepharedir):
        if entry in keep:
            logger.info(f"    Keeping: {entry}")
            continue
        logger.info(f"    Removing: {entry}")
        entry_path = os.path.join(lepharedir, entry)
        if os.path.isdir(entry_path):
            shutil.rmtree(entry_path)
        else:
            os.remove(entry_path)

    logger.info("Verifying required assets...")
    missing = [
        path
        for path in (
            os.path.join(lepharedir, "opa"),
            os.path.join(lepharedir, "ext"),
            os.path.join(lepharedir, "alloutputkeys.txt"),
            model_pickle,
            informer_run_dir,
            os.path.join(informer_run_dir, "lib_mag"),
        )
        if not os.path.exists(path)
    ]
    if missing:
        missing_list = "\n".join(f"  - {path}" for path in missing)
        raise RuntimeError(
            f"Bootstrap verification failed. Missing artifacts:\n{missing_list}"
        )
    logger.info("All required artifacts are present.")

    logger.info("Setup complete.")
    logger.info(f"Model:       {model_pickle}")
    logger.info(f"Informer:    {informer_run_dir}")
    logger.info(f"Catalog:     {catalog_path} (kept, reusable as an input catalog)")
    logger.info(f"LEPHAREDIR:  {lepharedir} (trimmed to estimator essentials)")
    logger.info(f"LEPHAREWORK: {lepharework}")


def main(argv=None):
    """Main function to process Roman catalog data."""
    parser = _get_parser()
    args = parser.parse_args(argv)

    if args.setup:
        run_setup(
            nobj=args.nobj,
            simulated_catalog_filename=args.simulated_catalog_filename,
        )
        return

    logger.info("Starting Roman catalog processing")
    logger.info(f"Using photo-z algorithm: {args.algorithm}")
    rcp = RomanCatalogProcess(
        config_filename=args.config_filename,
        model_filename=args.model_filename,
        algorithm=args.algorithm,
    )
    rcp.process(
        input_filename=args.input_filename,
        output_filename=args.output_filename,
        output_format=args.output_format,
        fit_colname=args.fit_colname,
        fit_err_colname=args.fit_err_colname,
    )
    logger.info("Roman catalog processing completed")
