"""Kernel-layer tests never touch the user's caches.

The generated Triton sources (``TE3NN_CACHE_DIR``, default ``~/.cache/te3nn/triton``) and the tuning caches
(``TE3NN_TUNE_DIR``, default ``~/.cache/te3nn/tune``) of the whole session go to a temporary directory. The variables
are set when this file is imported (before the test modules of this directory are collected) and stay set until the end
of the session, so that subprocesses started by the tests (``env=dict(os.environ, ...)`` or no ``env`` at all) inherit
them; tests that need their own directory override them with ``monkeypatch``.
"""
import atexit
import os
import shutil
import sys
import tempfile

import pytest

_VARIABLES = {"TE3NN_CACHE_DIR": "triton", "TE3NN_TUNE_DIR": "tune"}
_STATE = {}


def _redirect() -> str:
    """Point the cache variables at a new temporary directory (once per session) and return it."""
    if "root" not in _STATE:
        root = tempfile.mkdtemp(prefix="te3nn-tests-")
        atexit.register(shutil.rmtree, root, True)  # (also when no test of this directory ran its fixture)
        _STATE["root"] = root
        _STATE["previous"] = {name: os.environ.get(name) for name in _VARIABLES}
        for name, leaf in _VARIABLES.items():
            os.environ[name] = os.path.join(root, leaf)
    return _STATE["root"]


def _forget_library_state() -> None:
    """Drop what the library remembers about cache directories and their contents (it reads the variables again)."""
    codegen = sys.modules.get("te3nn.kernels.backends.triton.codegen")
    if codegen is not None:
        codegen._PROCESS_DIR[:] = []  # the last-resort directory of an earlier, unusable configuration
    tune = sys.modules.get("te3nn.kernels.backends.triton.tune")
    if tune is not None:
        tune.reset()  # parsed cache files, memoized selections
    dispatch = sys.modules.get("te3nn.kernels.dispatch")
    if dispatch is not None:
        dispatch.clear_fastest_decisions()


_redirect()  # at import: also covers module-level code of the test modules and the collection itself


@pytest.fixture(scope="session", autouse=True)
def te3nn_cache_dirs():
    """``TE3NN_CACHE_DIR`` and ``TE3NN_TUNE_DIR`` point into a temporary directory for the whole session (removed at its
    end, the variables restored); yields that directory."""
    root = _redirect()
    _forget_library_state()
    yield root
    for name, value in _STATE.pop("previous").items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _STATE.pop("root")
    _forget_library_state()
    shutil.rmtree(root, ignore_errors=True)
