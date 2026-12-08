"""The session fixture of ``conftest.py`` keeps the kernel tests out of the user's caches (``~/.cache/te3nn``)."""
import os
import subprocess
import sys
import tempfile

import pytest

from te3nn.kernels import dispatch


def _inside(path, root):
    return os.path.commonpath([os.path.realpath(path), os.path.realpath(root)]) == os.path.realpath(root)


def test_caches_point_into_the_session_directory(te3nn_cache_dirs):
    root = te3nn_cache_dirs
    home = os.path.join(os.path.expanduser("~"), ".cache", "te3nn")
    assert _inside(root, tempfile.gettempdir()) and not _inside(root, home)
    assert os.environ["TE3NN_CACHE_DIR"] == os.path.join(root, "triton")
    assert os.environ["TE3NN_TUNE_DIR"] == os.path.join(root, "tune")
    assert dispatch.tune_dir() == os.path.join(root, "tune")
    # subprocesses of the tests inherit the variables (with env=dict(os.environ, ...) or without env)
    code = "import os; print(os.environ['TE3NN_CACHE_DIR']); print(os.environ['TE3NN_TUNE_DIR'])"
    for env in (None, dict(os.environ, OMP_NUM_THREADS="1")):
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, universal_newlines=True, check=True
        )
        assert out.stdout.split() == [os.path.join(root, "triton"), os.path.join(root, "tune")]


def test_generated_sources_go_to_the_session_directory(te3nn_cache_dirs, monkeypatch):
    """What the library resolves when it writes: the generated Triton sources and the tuning cache."""
    pytest.importorskip("triton")
    from te3nn.kernels.backends.triton import codegen, tune

    assert codegen.cache_dir() == os.path.join(te3nn_cache_dirs, "triton")
    assert tune.tune_dir() == os.path.join(te3nn_cache_dirs, "tune")
    assert codegen._writable_dir() == codegen.cache_dir()
    path = codegen.source_path("# written by cache_dirs_test\n")
    assert _inside(path, te3nn_cache_dirs) and os.path.isfile(path)
    os.unlink(path)
