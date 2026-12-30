"""Registry of photo-z algorithm backends."""

from __future__ import annotations

from typing import Optional, Type, Union

from roman_photoz.backends.base import PhotoZBackend
from roman_photoz.backends.lephare import LephareBackend

# Algorithm id → backend class.
_BACKENDS: dict[str, Type[PhotoZBackend]] = {
    LephareBackend.id: LephareBackend,
}

# BPZ is optional (roman_photoz[bpz] / pz-rail-bpz).
try:
    from roman_photoz.backends.bpz import BpzBackend

    _BACKENDS[BpzBackend.id] = BpzBackend
except ImportError:
    pass

DEFAULT_ALGORITHM = LephareBackend.id


def available_algorithms() -> list[str]:
    """Return registered algorithm ids in stable order."""
    return sorted(_BACKENDS)


def register_backend(backend_cls: Type[PhotoZBackend]) -> None:
    """Register or replace a backend class under ``backend_cls.id``."""
    if not getattr(backend_cls, "id", None):
        raise ValueError("PhotoZBackend subclass must define a non-empty id")
    _BACKENDS[backend_cls.id] = backend_cls


def get_backend(
    algorithm: str = DEFAULT_ALGORITHM,
    *,
    config: Optional[Union[dict, str]] = None,
    model_filename: str = "roman_model.pkl",
) -> PhotoZBackend:
    """
    Instantiate a backend by algorithm id.

    Parameters
    ----------
    algorithm :
        Backend id (default: ``\"lephare\"``).
    config :
        Optional config dict or JSON path passed to the backend constructor.
    model_filename :
        Model filename for backends that use a pickle (LePhare).
    """
    key = (algorithm or DEFAULT_ALGORITHM).lower()
    try:
        cls = _BACKENDS[key]
    except KeyError as exc:
        known = ", ".join(available_algorithms()) or "(none)"
        raise ValueError(
            f"Unknown photo-z algorithm '{algorithm}'. Available: {known}"
        ) from exc

    # LePhare (and future backends with the same constructor signature).
    try:
        return cls(config=config, model_filename=model_filename)  # type: ignore[call-arg]
    except TypeError:
        return cls(config=config)  # type: ignore[call-arg]
