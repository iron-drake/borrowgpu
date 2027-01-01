"""Run JAX on another computer's GPU through a browser tab."""

from importlib import import_module

_PLACES = {"client": ["RemoteArray", "Tab", "TabError", "connect"], "recorder": ["Program", "Unsupported", "record"]}
__all__ = sorted(name for names in _PLACES.values() for name in names)


def __getattr__(name):
    """Loads JAX only when it is needed: a relay runs without it."""
    for module, names in _PLACES.items():
        if name in names:
            return getattr(import_module(f".{module}", __name__), name)
    raise AttributeError(f"borrowgpu has no {name}")
