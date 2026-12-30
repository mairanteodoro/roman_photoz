"""Map backend results onto RAD MultibandSourceCatalog photo-z columns."""

from __future__ import annotations

import numpy as np

from roman_photoz.backends.base import (
    CORE_RAD_PHOTOZ_COLUMNS,
    RAD_PHOTOZ_COLUMNS,
    BackendResult,
)
from roman_photoz.logger import logger

# Canonical LePhare ancillary → RAD names (historical mapping).
LEPHARE_ANCIL_TO_RAD: dict[str, str] = {
    "Z_BEST": "photoz",
    "Z_BEST68_HIGH": "photoz_high68",
    "Z_BEST90_HIGH": "photoz_high90",
    "Z_BEST99_HIGH": "photoz_high99",
    "Z_BEST68_LOW": "photoz_low68",
    "Z_BEST90_LOW": "photoz_low90",
    "Z_BEST99_LOW": "photoz_low99",
    "CHI_BEST": "photoz_gof",
    "MOD_BEST": "photoz_sed",
}

# RAD column name → LePhare ancillary key (historical mapping).
PHOTOZ_COLUMN_MAP: dict[str, str] = {
    "photoz": "Z_BEST",
    "photoz_high68": "Z_BEST68_HIGH",
    "photoz_high90": "Z_BEST90_HIGH",
    "photoz_high99": "Z_BEST99_HIGH",
    "photoz_low68": "Z_BEST68_LOW",
    "photoz_low90": "Z_BEST90_LOW",
    "photoz_low99": "Z_BEST99_LOW",
    "photoz_gof": "CHI_BEST",
    "photoz_sed": "MOD_BEST",
}


def normalize_ancil_to_rad(
    ancil: dict,
    *,
    n_rows: int,
    algorithm_id: str,
    column_map: dict[str, str] | None = None,
    raw: object = None,
) -> BackendResult:
    """
    Convert algorithm-native ancillary arrays into RAD photo-z columns.

    Missing mapped keys become NaN (or empty arrays when ``n_rows == 0``).
    Core columns that are missing are logged as capability gaps.
    """
    mapping = column_map or PHOTOZ_COLUMN_MAP
    columns: dict[str, np.ndarray] = {}
    capabilities: dict[str, bool] = {}

    for rad_name in RAD_PHOTOZ_COLUMNS:
        ancil_key = mapping.get(rad_name)
        values = None
        if ancil_key is not None and ancil is not None and ancil_key in ancil:
            values = np.asarray(ancil[ancil_key])

        if values is None:
            capabilities[rad_name] = False
            if n_rows == 0:
                columns[rad_name] = np.array([], dtype=np.float64)
            else:
                columns[rad_name] = np.full(n_rows, np.nan, dtype=np.float64)
            if rad_name in CORE_RAD_PHOTOZ_COLUMNS and n_rows > 0:
                logger.info(
                    f"Backend '{algorithm_id}' did not provide core column "
                    f"'{rad_name}' (ancil key '{ancil_key}'); filling with NaN."
                )
        else:
            capabilities[rad_name] = True
            columns[rad_name] = values

    return BackendResult(
        columns=columns,
        n_rows=n_rows,
        algorithm_id=algorithm_id,
        raw=raw,
        capabilities=capabilities,
    )


def empty_rad_columns(n_rows: int = 0) -> dict[str, np.ndarray]:
    """Return empty or NaN-filled arrays for every RAD photo-z column."""
    out: dict[str, np.ndarray] = {}
    for name in RAD_PHOTOZ_COLUMNS:
        if n_rows == 0:
            out[name] = np.array([], dtype=np.float64)
        else:
            out[name] = np.full(n_rows, np.nan, dtype=np.float64)
    return out
