"""Photo-z backend contract shared by algorithm implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from astropy.table import Table

# RAD MultibandSourceCatalog photo-z column names.
# Core subset is required for every backend; remaining columns may be NaN.
RAD_PHOTOZ_COLUMNS: tuple[str, ...] = (
    "photoz",
    "photoz_high68",
    "photoz_high90",
    "photoz_high99",
    "photoz_low68",
    "photoz_low90",
    "photoz_low99",
    "photoz_gof",
    "photoz_sed",
)

# Columns every backend must populate with real values when possible.
CORE_RAD_PHOTOZ_COLUMNS: tuple[str, ...] = (
    "photoz",
    "photoz_low68",
    "photoz_high68",
    "photoz_gof",
)


@dataclass
class BackendResult:
    """
    Algorithm-agnostic estimation result ready for RAD writeout.

    Parameters
    ----------
    columns :
        Mapping of RAD photo-z column name -> per-object values.
    n_rows :
        Number of catalog rows represented.
    algorithm_id :
        Backend identifier (e.g. ``\"lephare\"``).
    raw :
        Optional original estimator handle (e.g. RAIL QP ensemble) for
        research paths. Not required for RAD writeout.
    capabilities :
        Declared availability of each RAD column (True if filled with a real
        estimate rather than NaN filler).
    """

    columns: dict[str, np.ndarray]
    n_rows: int
    algorithm_id: str
    raw: Any = None
    capabilities: dict[str, bool] = field(default_factory=dict)

    def get(self, rad_name: str) -> np.ndarray:
        """Return values for a RAD column, or an empty/NaN array if missing."""
        if rad_name in self.columns:
            return self.columns[rad_name]
        if self.n_rows == 0:
            return np.array([], dtype=np.float64)
        return np.full(self.n_rows, np.nan, dtype=np.float64)


class PhotoZBackend(ABC):
    """
    Thin algorithm boundary used by :class:`~roman_photoz.roman_catalog_process.RomanCatalogProcess`.

    Implementations wrap RAIL Informer/Estimator stages (or equivalent) and
    return :class:`BackendResult` values mapped to RAD column names.
    """

    #: Stable algorithm id used by CLI / registry (e.g. ``\"lephare\"``, ``\"bpz\"``).
    id: str = "base"

    @abstractmethod
    def describe_outputs(self) -> dict[str, bool]:
        """
        Return which RAD photo-z columns this backend can populate.

        Keys are names from :data:`RAD_PHOTOZ_COLUMNS`; values are True when
        the backend provides a real estimate (not only NaN fillers).
        """

    @abstractmethod
    def inform(
        self,
        catalog: Table,
        flux_cols: list[str],
        flux_err_cols: list[str],
        *,
        config: Optional[dict] = None,
    ) -> Any:
        """
        Build or refresh the algorithm model from catalog / setup context.

        Returns
        -------
        model_ref
            Backend-specific model handle (path, dict, RAIL handle, …).
        """

    @abstractmethod
    def estimate(
        self,
        catalog: Table,
        flux_cols: list[str],
        flux_err_cols: list[str],
        *,
        model_ref: Any = None,
        config: Optional[dict] = None,
    ) -> BackendResult:
        """
        Run photo-z estimation on ``catalog``.

        Parameters
        ----------
        catalog :
            Ingress table with flux / error columns.
        flux_cols, flux_err_cols :
            Column names matching the catalog.
        model_ref :
            Optional pre-built model; backends may load a default if None.
        config :
            Optional algorithm config (RAIL stage kwargs / keymap).
        """

    def empty_result(self, n_rows: int = 0) -> BackendResult:
        """Build a BackendResult filled with empty/NaN RAD columns."""
        columns: dict[str, np.ndarray] = {}
        for name in RAD_PHOTOZ_COLUMNS:
            if n_rows == 0:
                columns[name] = np.array([], dtype=np.float64)
            else:
                columns[name] = np.full(n_rows, np.nan, dtype=np.float64)
        return BackendResult(
            columns=columns,
            n_rows=n_rows,
            algorithm_id=self.id,
            raw=None,
            capabilities={name: False for name in RAD_PHOTOZ_COLUMNS},
        )
