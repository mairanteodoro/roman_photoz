"""Photo-z algorithm backends for roman_photoz."""

from roman_photoz.backends.base import (
    CORE_RAD_PHOTOZ_COLUMNS,
    RAD_PHOTOZ_COLUMNS,
    BackendResult,
    PhotoZBackend,
)
from roman_photoz.backends.lephare import (
    DEFAULT_OUTPUT_KEYWORDS,
    LEPHAREDIR,
    LEPHAREWORK,
    LephareBackend,
    get_informer_run_dir,
    load_portable_informer_model,
)
from roman_photoz.backends.normalize import PHOTOZ_COLUMN_MAP, normalize_ancil_to_rad
from roman_photoz.backends.registry import (
    DEFAULT_ALGORITHM,
    available_algorithms,
    get_backend,
    register_backend,
)

try:
    from roman_photoz.backends.bpz import BpzBackend
except ImportError:  # pragma: no cover
    BpzBackend = None  # type: ignore[misc, assignment]

__all__ = [
    "BackendResult",
    "BpzBackend",
    "CORE_RAD_PHOTOZ_COLUMNS",
    "DEFAULT_ALGORITHM",
    "DEFAULT_OUTPUT_KEYWORDS",
    "LEPHAREDIR",
    "LEPHAREWORK",
    "LephareBackend",
    "PHOTOZ_COLUMN_MAP",
    "PhotoZBackend",
    "RAD_PHOTOZ_COLUMNS",
    "available_algorithms",
    "get_backend",
    "get_informer_run_dir",
    "load_portable_informer_model",
    "normalize_ancil_to_rad",
    "register_backend",
]
