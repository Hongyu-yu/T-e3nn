__version__ = "2.0.0"


from typing import Dict


_OPT_DEFAULTS: Dict[str, bool] = dict(
    specialized_code=True,
    optimize_einsums=True,
    jit_script_fx=True,
)


def set_optimization_defaults(**kwargs) -> None:
    r"""Globally set the default optimization settings.

    Parameters
    ----------
    **kwargs
        Keyword arguments to set the default optimization settings.
    """
    for k, v in kwargs.items():
        if k not in _OPT_DEFAULTS:
            raise ValueError(f"Unknown optimization option: {k}")
        _OPT_DEFAULTS[k] = v


def get_optimization_defaults() -> Dict[str, bool]:
    r"""Get the global default optimization settings."""
    return dict(_OPT_DEFAULTS)


from te3nn import o3 as o3  # noqa: F401, E402
from te3nn import nn as nn  # noqa: F401, E402
from te3nn import io as io  # noqa: F401, E402
from te3nn import math as math  # noqa: F401, E402
from te3nn import util as util  # noqa: F401, E402


def __getattr__(name: str):
    if name == "kernels":
        import importlib

        value = importlib.import_module("te3nn.kernels")
        globals()["kernels"] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"kernels"})
