import os
import pickle
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
from astropy.table import Table

from roman_photoz.default_config_file import default_roman_config
from roman_photoz.roman_catalog_process import (
    DEFAULT_OUTPUT_KEYWORDS,
    PHOTOZ_COLUMN_MAP,
    RomanCatalogProcess,
    get_informer_run_dir,
    load_portable_informer_model,
)


@pytest.fixture
def roman_catalog_process():
    """Create a basic RomanCatalogProcess instance for testing"""
    return RomanCatalogProcess(config_filename=default_roman_config)


class TestRomanCatalogProcess:
    """Test class for the RomanCatalogProcess"""

    def test_init_with_default_model_filename(self):
        """Test initialization with default model filename"""
        rcp = RomanCatalogProcess(config_filename=default_roman_config)
        assert rcp.model_filename == "roman_model.pkl"
        assert "roman_model.pkl" in rcp.informer_model_path

    def test_init_with_custom_model_filename(self):
        """Test initialization with custom model filename"""
        custom_model = "custom_model.pkl"
        rcp = RomanCatalogProcess(
            config_filename=default_roman_config, model_filename=custom_model
        )
        assert rcp.model_filename == custom_model
        assert custom_model in rcp.informer_model_path

    @pytest.mark.parametrize("file_exists, expected", [(True, True), (False, False)])
    def test_informer_model_exists(self, file_exists, expected):
        """Test informer_model_exists for present and missing model files.

        Purpose: ensure the property reflects whether the informer model path
        exists, without globally mocking os.path.exists (which also breaks
        package-data lookups during RomanCatalogProcess initialization).
        """
        rcp = RomanCatalogProcess(config_filename=default_roman_config)
        with patch(
            "roman_photoz.backends.lephare.os.path.exists",
            return_value=file_exists,
        ) as mock_path_exists:
            assert rcp.informer_model_exists is expected
            mock_path_exists.assert_called_with(rcp.informer_model_path)

    @patch("roman_photoz.backends.lephare.LephareInformer")
    def test_create_informer_stage_uses_correct_model(self, mock_informer):
        """Test that create_informer_stage uses the correct model path"""
        # Setup the mock
        mock_stage = MagicMock()
        mock_informer.make_stage.return_value = mock_stage

        # Create RCP with custom model
        custom_model = "special_model.pkl"
        rcp = RomanCatalogProcess(
            config_filename=default_roman_config, model_filename=custom_model
        )

        # Add required attributes for create_informer_stage
        rcp.flux_cols = ["flux_F158"]
        rcp.flux_err_cols = ["flux_err_F158"]
        rcp.data = {}

        # Call the method
        rcp._create_informer_stage()

        # Check that the correct model path was used
        call_args = mock_informer.make_stage.call_args[1]
        assert custom_model in call_args["model"]

        # Check that inform was called
        mock_stage.inform.assert_called_once()

    @patch("argparse.ArgumentParser.parse_args")
    @patch("roman_photoz.roman_catalog_process.RomanCatalogProcess")
    def test_main_function_passes_correct_args(self, mock_rcp_class, mock_parse_args):
        """Test that the main() function in the roman_catalog_process.py module
        is initialized correctly and that it correctly passes command-line
        arguments to the RomanCatalogProcess class and its methods"""
        from roman_photoz.roman_catalog_process import main

        # Setup mock args
        mock_args = MagicMock()
        mock_args.setup = False
        mock_args.config_filename = ""
        mock_args.model_filename = "test_model.pkl"
        mock_args.input_path = "test_path"
        mock_args.input_filename = "test_input.asdf"
        mock_args.output_path = "test_output_path"
        mock_args.output_filename = "test_output.asdf"
        mock_args.output_format = "parquet"
        mock_args.save_results = True
        mock_args.fit_colname = "segment_{}_flux"
        mock_args.fit_err_colname = "segment_{}_flux_err"
        mock_args.algorithm = "lephare"
        mock_parse_args.return_value = mock_args

        # Setup mock rcp instance
        mock_rcp = MagicMock()
        mock_rcp_class.return_value = mock_rcp

        # Call main
        main()

        # Check that RomanCatalogProcess was initialized with the correct model_filename
        mock_rcp_class.assert_called_once_with(
            config_filename=mock_args.config_filename,
            model_filename=mock_args.model_filename,
            algorithm=mock_args.algorithm,
        )

        # Check that process was called with the correct arguments
        mock_rcp.process.assert_called_once_with(
            input_filename=mock_args.input_filename,
            output_filename=mock_args.output_filename,
            output_format=mock_args.output_format,
            fit_colname=mock_args.fit_colname,
            fit_err_colname=mock_args.fit_err_colname,
        )

    @patch("argparse.ArgumentParser.parse_args")
    @patch("roman_photoz.roman_catalog_process.run_setup")
    @patch("roman_photoz.roman_catalog_process.RomanCatalogProcess")
    def test_main_function_dispatches_to_setup(
        self, mock_rcp_class, mock_run_setup, mock_parse_args
    ):
        """Test that main() calls run_setup() (and not the normal catalog
        processing path) when --setup is passed."""
        from roman_photoz.roman_catalog_process import main

        mock_args = MagicMock()
        mock_args.setup = True
        mock_args.nobj = 123
        mock_args.simulated_catalog_filename = "test_catalog.parquet"
        mock_parse_args.return_value = mock_args

        main()

        mock_run_setup.assert_called_once_with(
            nobj=mock_args.nobj,
            simulated_catalog_filename=mock_args.simulated_catalog_filename,
        )
        mock_rcp_class.assert_not_called()

    @pytest.mark.parametrize(
        "model_exists, should_create_informer",
        [
            (
                False,
                True,
            ),  # When model doesn't exist, create_informer_stage should be called
            (
                True,
                False,
            ),  # When model exists, create_informer_stage should NOT be called
        ],
    )
    @patch(
        "roman_photoz.roman_catalog_process.RomanCatalogProcess._create_informer_stage"
    )
    @patch(
        "roman_photoz.roman_catalog_process.RomanCatalogProcess._create_estimator_stage"
    )
    def test_process_model_existence(
        self,
        mock_create_estimator,
        mock_create_informer,
        model_exists,
        should_create_informer,
    ):
        """Test that process() builds the informer only when the model is missing.

        Purpose: verify create_informer_stage is gated on informer_model_exists,
        without mocking os.path.exists globally (package data must remain
        readable during RomanCatalogProcess initialization).
        """
        # Create RCP instance before patching model existence
        rcp = RomanCatalogProcess(config_filename=default_roman_config)

        # Non-empty table so process continues past the empty-catalog short-circuit
        rcp._get_data = MagicMock(
            return_value=Table({"label": [1], "segment_f158_flux": [1.0]})
        )
        rcp._format_data = MagicMock()
        rcp._update_input = MagicMock()

        with patch.object(
            RomanCatalogProcess,
            "informer_model_exists",
            new_callable=PropertyMock,
            return_value=model_exists,
        ):
            # Call process method
            rcp.process(input_filename="test")

        # Verify create_informer_stage was called or not based on model existence
        if should_create_informer:
            mock_create_informer.assert_called_once()
        else:
            mock_create_informer.assert_not_called()

        # Verify create_estimator_stage was always called for non-empty catalogs
        mock_create_estimator.assert_called_once()

    @patch(
        "roman_photoz.roman_catalog_process.RomanCatalogProcess._create_informer_stage"
    )
    @patch(
        "roman_photoz.roman_catalog_process.RomanCatalogProcess._create_estimator_stage"
    )
    @patch("roman_photoz.roman_catalog_process.RomanCatalogProcess._save_results")
    def test_process_skips_estimator_for_empty_catalog(
        self,
        mock_save_results,
        mock_create_estimator,
        mock_create_informer,
    ):
        """Purpose: empty input catalogs must skip estimation and still save.

        Survey tiles can contain zero detections; roman-photoz should not call
        LePhare in that case, and should still write empty photo-z columns via
        _save_results.
        """
        rcp = RomanCatalogProcess(config_filename=default_roman_config)
        rcp._get_data = MagicMock(return_value=Table())

        with patch.object(
            RomanCatalogProcess,
            "informer_model_exists",
            new_callable=PropertyMock,
            return_value=True,
        ):
            rcp.process(input_filename="empty_catalog.parquet")

        mock_create_informer.assert_not_called()
        mock_create_estimator.assert_not_called()
        mock_save_results.assert_called_once()
        assert rcp.estimated is None

    def test_update_input_adds_empty_photoz_columns(self, tmp_path):
        """Purpose: empty catalogs still receive RAD photo-z columns and metadata."""
        import pyarrow.parquet as pq

        input_path = tmp_path / "empty_input.parquet"
        Table(
            {
                "label": [],
                "segment_f158_flux": [],
                "segment_f158_flux_err": [],
            }
        ).write(input_path, format="parquet")

        rcp = RomanCatalogProcess(config_filename=default_roman_config)
        rcp.input_filename = str(input_path)
        rcp.data = Table()
        rcp.estimated = None

        rcp._update_input(str(input_path), save_results=False)

        assert rcp.results.num_rows == 0
        for col in PHOTOZ_COLUMN_MAP:
            assert col in rcp.results.column_names
            assert len(rcp.results[col]) == 0
            field = rcp.results.schema.field(col)
            assert field.metadata is not None
            assert b"description" in field.metadata

        # In-place save path should also succeed
        rcp._update_input(str(input_path), save_results=True)
        saved = pq.read_table(input_path)
        assert saved.num_rows == 0
        for col in PHOTOZ_COLUMN_MAP:
            assert col in saved.column_names

    @pytest.mark.parametrize(
        "model_filename, env_settings, expected_dirname",
        [
            # Test with default filename and different INFORMER_MODEL_PATH values
            (
                "roman_model.pkl",
                {"INFORMER_MODEL_PATH": "/mock/informer/model/path"},
                "/mock/informer/model/path",
            ),
            (
                "roman_model.pkl",
                {"INFORMER_MODEL_PATH": "/another/mock/path"},
                "/another/mock/path",
            ),
            # INFORMER_MODEL_PATH may point directly at the pickle file
            (
                "roman_model.pkl",
                {"INFORMER_MODEL_PATH": "/mock/informer/model/path/roman_model.pkl"},
                "/mock/informer/model/path",
            ),
            # Test with custom filenames and different INFORMER_MODEL_PATH values
            (
                "custom_model.pkl",
                {"INFORMER_MODEL_PATH": "/mock/informer/model/path"},
                "/mock/informer/model/path",
            ),
            (
                "special_model.pkl",
                {"INFORMER_MODEL_PATH": "/another/mock/path"},
                "/another/mock/path",
            ),
            # Test fallback to LEPHAREWORK when INFORMER_MODEL_PATH is not set
            (
                "roman_model.pkl",
                {"LEPHAREWORK": "/lepharework/path"},
                "/lepharework/path",
            ),
            (
                "custom_model.pkl",
                {"LEPHAREWORK": "/lepharework/path"},
                "/lepharework/path",
            ),
            # Test default behavior when neither env var is set (empty path)
            ("roman_model.pkl", {}, ""),
            ("custom_model.pkl", {}, ""),
        ],
    )
    def test_informer_model_path(
        self, monkeypatch, model_filename, env_settings, expected_dirname
    ):
        """Test that informer_model_path property correctly combines path and filename.

        Purpose: ensure model path resolution supports both directory and file
        values for INFORMER_MODEL_PATH, and falls back to LEPHAREWORK.

        The test verifies:
        1. Correct use of INFORMER_MODEL_PATH when set to a directory
        2. Correct use of INFORMER_MODEL_PATH when set to the pickle file itself
        3. Fallback to LEPHAREWORK when INFORMER_MODEL_PATH is not set
        4. Proper path combination with different model filenames
        """
        # Save original environment variables
        original_env = {}
        for var in ["INFORMER_MODEL_PATH", "LEPHAREWORK"]:
            if var in os.environ:
                original_env[var] = os.environ[var]
                monkeypatch.delenv(var)

        try:
            # Set environment variables according to test case
            for var, value in env_settings.items():
                monkeypatch.setenv(var, value)

            # Initialize RomanCatalogProcess with the test model filename
            rcp = RomanCatalogProcess(model_filename=model_filename)

            # Check both components of the path
            expected_path = os.path.join(expected_dirname, model_filename)
            assert (
                rcp.informer_model_path == expected_path
            ), f"Full path does not match. Expected: {expected_path}"

            # Verify the directory part matches expected_dirname
            path_dirname = os.path.dirname(rcp.informer_model_path)
            assert (
                path_dirname == expected_dirname
            ), f"Directory part does not match. Expected: {expected_dirname}"

            # Verify the filename part matches model_filename
            path_basename = os.path.basename(rcp.informer_model_path)
            assert (
                path_basename == model_filename
            ), f"Filename part does not match. Expected: {model_filename}"

        finally:
            # Restore original environment variables
            for var in ["INFORMER_MODEL_PATH", "LEPHAREWORK"]:
                if var in original_env:
                    monkeypatch.setenv(var, original_env[var])
                elif var in os.environ:
                    monkeypatch.delenv(var)

    def test_informer_run_dir_follows_lepharework(self, monkeypatch, tmp_path):
        """Purpose: estimation must use the local sibling inform_roman tree."""
        lepharework = tmp_path / "package" / "lephare_work"
        lepharework.mkdir(parents=True)
        monkeypatch.setenv("LEPHAREWORK", str(lepharework))

        rcp = RomanCatalogProcess(config_filename=default_roman_config)
        expected = str((lepharework.parent / "inform_roman").resolve())
        assert rcp.informer_run_dir == expected
        assert get_informer_run_dir(str(lepharework)) == expected

    def test_load_portable_informer_model_rewrites_absolute_paths(self, tmp_path):
        """Purpose: relocated pickles must not retain the original host paths."""
        model_path = tmp_path / "roman_model.pkl"
        old_run_dir = "/System/Volumes/Data/grp/roman/old/inform_roman"
        old_filter_rep = "/grp/roman/old/lephare_data/filt"
        old_para_out = "/Users/someone/roman_photoz/roman_photoz/data/default_roman_output.para"
        with open(model_path, "wb") as handle:
            pickle.dump(
                {
                    "run_dir": old_run_dir,
                    "lephare_config": {
                        "FILTER_REP": old_filter_rep,
                        "PARA_OUT": old_para_out,
                        "Z_STEP": "0.04,0.,4.0",
                    },
                    "offsets": [0.0],
                },
                handle,
            )

        new_run_dir = str(tmp_path / "inform_roman")

        portable = load_portable_informer_model(str(model_path), run_dir=new_run_dir)

        assert portable["run_dir"] == new_run_dir
        assert portable["lephare_config"]["FILTER_REP"] == str(
            Path(new_run_dir) / "filt"
        )
        assert portable["lephare_config"]["PARA_OUT"] == DEFAULT_OUTPUT_KEYWORDS
        assert portable["lephare_config"]["Z_STEP"] == "0.04,0.,4.0"
        assert portable["offsets"] == [0.0]

    @patch("roman_photoz.backends.lephare.LephareEstimator")
    def test_create_estimator_stage_uses_portable_model_and_local_run_dir(
        self, mock_estimator, tmp_path, monkeypatch
    ):
        """Purpose: estimator must ignore baked-in absolute run_dir paths."""
        package_root = tmp_path / "assets"
        lepharework = package_root / "lephare_work"
        lepharedir = package_root / "lephare_data"
        inform_roman = package_root / "inform_roman"
        lepharework.mkdir(parents=True)
        lepharedir.mkdir(parents=True)
        inform_roman.mkdir(parents=True)

        model_path = lepharework / "roman_model.pkl"
        with open(model_path, "wb") as handle:
            pickle.dump(
                {
                    "run_dir": "/System/Volumes/Data/grp/roman/old/inform_roman",
                    "lephare_config": {
                        "FILTER_REP": "/grp/roman/old/lephare_data/filt",
                        "PARA_OUT": "/Users/old/default_roman_output.para",
                        "Z_STEP": "0.04,0.,4.0",
                    },
                    "offsets": None,
                },
                handle,
            )

        monkeypatch.setenv("LEPHAREWORK", str(lepharework))
        monkeypatch.setenv("LEPHAREDIR", str(lepharedir))
        monkeypatch.setenv("INFORMER_MODEL_PATH", str(lepharework))

        mock_stage = MagicMock()
        mock_estimator.make_stage.return_value = mock_stage

        rcp = RomanCatalogProcess(config_filename=default_roman_config)
        rcp.flux_cols = ["segment_f158_flux"]
        rcp.flux_err_cols = ["segment_f158_flux_err"]
        rcp.data = Table()

        rcp._create_estimator_stage()

        call_kwargs = mock_estimator.make_stage.call_args.kwargs
        expected_run_dir = str(inform_roman.resolve())
        assert call_kwargs["run_dir"] == expected_run_dir

        model = call_kwargs["model"]
        assert isinstance(model, dict)
        assert model["run_dir"] == expected_run_dir
        assert model["lephare_config"]["FILTER_REP"] == str(Path(expected_run_dir) / "filt")
        assert model["lephare_config"]["PARA_OUT"] == DEFAULT_OUTPUT_KEYWORDS
        mock_stage.estimate.assert_called_once_with(rcp.data)


class TestRunSetup:
    """Test class for the run_setup() bootstrap helper."""

    def _make_lephare_assets(self, tmp_path):
        """Pre-create the LEPHAREDIR/LEPHAREWORK assets that run_setup expects
        to find after the (mocked) download/build steps have "run"."""
        lepharedir = tmp_path / "lephare_data"
        lepharework = tmp_path / "lephare_work"
        inform_roman = tmp_path / "inform_roman"
        (lepharedir / "opa").mkdir(parents=True)
        (lepharedir / "ext").mkdir(parents=True)
        (lepharedir / "vega").mkdir(parents=True)
        (lepharedir / "unused_dir").mkdir(parents=True)
        (lepharedir / "alloutputkeys.txt").write_text("")
        lepharework.mkdir(parents=True)
        (inform_roman / "lib_mag").mkdir(parents=True)
        with open(lepharework / "roman_model.pkl", "wb") as handle:
            pickle.dump(
                {
                    "run_dir": "/old/host/inform_roman",
                    "lephare_config": {
                        "FILTER_REP": "/old/host/lephare_data/filt",
                        "PARA_OUT": "/old/host/default_roman_output.para",
                    },
                },
                handle,
            )
        return lepharedir, lepharework, inform_roman

    @patch("roman_photoz.roman_catalog_process.RomanCatalogProcess")
    @patch("roman_photoz.create_simulated_catalog.SimulatedCatalog")
    @patch("lephare.data_retrieval.get_auxiliary_data")
    def test_run_setup_falls_back_to_lephare_defaults_when_env_unset(
        self,
        mock_get_aux_data,
        mock_simulated_catalog_class,
        mock_rcp_class,
        tmp_path,
        monkeypatch,
    ):
        """run_setup() should fall back to the module-level LEPHAREDIR/
        LEPHAREWORK defaults (which mirror lephare's own default cache
        resolution) when the environment variables are not set."""
        from roman_photoz import roman_catalog_process
        from roman_photoz.roman_catalog_process import run_setup

        lepharedir, lepharework, inform_roman = self._make_lephare_assets(tmp_path)
        monkeypatch.delenv("LEPHAREDIR", raising=False)
        monkeypatch.delenv("LEPHAREWORK", raising=False)
        monkeypatch.setattr(roman_catalog_process, "LEPHAREDIR", lepharedir)
        monkeypatch.setattr(roman_catalog_process, "LEPHAREWORK", str(lepharework))

        mock_simulated_catalog = MagicMock()
        mock_simulated_catalog_class.return_value = mock_simulated_catalog

        def _fake_catalog_process(output_path, output_filename):
            (lepharework / output_filename).write_text("")

        mock_simulated_catalog.process.side_effect = _fake_catalog_process

        mock_rcp = MagicMock()
        mock_rcp_class.return_value = mock_rcp

        def _fake_process(input_filename):
            with open(lepharework / "roman_model.pkl", "wb") as handle:
                pickle.dump(
                    {
                        "run_dir": "/old/host/inform_roman",
                        "lephare_config": {
                            "FILTER_REP": "/old/host/lephare_data/filt",
                            "PARA_OUT": "/old/host/default_roman_output.para",
                        },
                    },
                    handle,
                )
            (inform_roman / "lib_mag").mkdir(parents=True, exist_ok=True)

        mock_rcp.process.side_effect = _fake_process

        run_setup(nobj=7, simulated_catalog_filename="catalog.parquet")

        mock_get_aux_data.assert_called_once()
        assert mock_get_aux_data.call_args.kwargs["lephare_dir"] == str(lepharedir)
        mock_simulated_catalog.process.assert_called_once_with(
            output_path=str(lepharework), output_filename="catalog.parquet"
        )
        # the simulated catalog is kept around for reuse, not deleted
        assert (lepharework / "catalog.parquet").exists()
        with open(lepharework / "roman_model.pkl", "rb") as handle:
            model = pickle.load(handle)
        assert model["run_dir"] == str(inform_roman.resolve())

    @patch("roman_photoz.roman_catalog_process.RomanCatalogProcess")
    @patch("roman_photoz.create_simulated_catalog.SimulatedCatalog")
    @patch("lephare.data_retrieval.get_auxiliary_data")
    def test_run_setup_happy_path(
        self,
        mock_get_aux_data,
        mock_simulated_catalog_class,
        mock_rcp_class,
        tmp_path,
        monkeypatch,
    ):
        """run_setup() should download aux data, create a simulated catalog,
        build the model, trim LEPHAREDIR, and verify required assets exist."""
        from roman_photoz.roman_catalog_process import run_setup

        lepharedir, lepharework, inform_roman = self._make_lephare_assets(tmp_path)
        monkeypatch.setenv("LEPHAREDIR", str(lepharedir))
        monkeypatch.setenv("LEPHAREWORK", str(lepharework))

        mock_simulated_catalog = MagicMock()
        mock_simulated_catalog_class.return_value = mock_simulated_catalog

        def _fake_catalog_process(output_path, output_filename):
            (lepharework / output_filename).write_text("")

        mock_simulated_catalog.process.side_effect = _fake_catalog_process

        mock_rcp = MagicMock()
        mock_rcp_class.return_value = mock_rcp

        def _fake_process(input_filename):
            # Simulate RomanCatalogProcess.process() (re-)creating the model
            # pickle after the stale one was removed by run_setup(), and
            # writing its log file alongside the catalog.
            with open(lepharework / "roman_model.pkl", "wb") as handle:
                pickle.dump(
                    {
                        "run_dir": "/old/host/inform_roman",
                        "lephare_config": {
                            "FILTER_REP": "/old/host/lephare_data/filt",
                            "PARA_OUT": "/old/host/default_roman_output.para",
                        },
                    },
                    handle,
                )
            (inform_roman / "lib_mag").mkdir(parents=True, exist_ok=True)
            (lepharework / "roman_photoz.log").write_text("")

        mock_rcp.process.side_effect = _fake_process

        run_setup(nobj=42, simulated_catalog_filename="catalog.parquet")

        # aux data was downloaded into LEPHAREDIR
        mock_get_aux_data.assert_called_once()
        assert mock_get_aux_data.call_args.kwargs["lephare_dir"] == str(lepharedir)

        # simulated catalog was created with the requested nobj
        mock_simulated_catalog_class.assert_called_once_with(nobj=42)
        mock_simulated_catalog.process.assert_called_once_with(
            output_path=str(lepharework), output_filename="catalog.parquet"
        )

        # informer/estimator stage was run against the simulated catalog
        catalog_path = os.path.join(str(lepharework), "catalog.parquet")
        mock_rcp.process.assert_called_once_with(input_filename=catalog_path)

        # the simulated catalog is kept around for reuse as an input catalog,
        # while the intermediate log file is removed
        assert os.path.exists(catalog_path)
        assert not os.path.exists(os.path.join(str(lepharework), "roman_photoz.log"))

        # published model pickle is rewritten for relocatable packaging
        with open(lepharework / "roman_model.pkl", "rb") as handle:
            model = pickle.load(handle)
        assert model["run_dir"] == str(inform_roman.resolve())
        assert model["lephare_config"]["FILTER_REP"] == str(
            Path(inform_roman.resolve()) / "filt"
        )
        assert model["lephare_config"]["PARA_OUT"] == DEFAULT_OUTPUT_KEYWORDS
        assert (inform_roman / "lib_mag").exists()

        # LEPHAREDIR was trimmed to estimator essentials
        remaining = {p.name for p in lepharedir.iterdir()}
        assert remaining == {"opa", "ext", "vega", "alloutputkeys.txt"}

    @patch("roman_photoz.roman_catalog_process.RomanCatalogProcess")
    @patch("roman_photoz.create_simulated_catalog.SimulatedCatalog")
    @patch("lephare.data_retrieval.get_auxiliary_data")
    def test_run_setup_raises_when_assets_missing(
        self,
        mock_get_aux_data,
        mock_simulated_catalog_class,
        mock_rcp_class,
        tmp_path,
        monkeypatch,
    ):
        """run_setup() should raise if required artifacts are missing after
        the bootstrap steps have run."""
        from roman_photoz.roman_catalog_process import run_setup

        # Only create LEPHAREDIR/LEPHAREWORK, not the required sub-assets,
        # so verification fails.
        lepharedir = tmp_path / "lephare_data"
        lepharework = tmp_path / "lephare_work"
        lepharedir.mkdir()
        lepharework.mkdir()
        monkeypatch.setenv("LEPHAREDIR", str(lepharedir))
        monkeypatch.setenv("LEPHAREWORK", str(lepharework))

        mock_simulated_catalog_class.return_value = MagicMock()
        mock_rcp_class.return_value = MagicMock()

        with pytest.raises(RuntimeError, match="Bootstrap verification failed"):
            run_setup()
