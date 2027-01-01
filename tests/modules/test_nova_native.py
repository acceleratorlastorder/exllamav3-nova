"""Compatibility of Nova's optional libraries without a CUDA build."""
import ctypes
from types import SimpleNamespace
import warnings

import pytest

from exllamav3.modules import nova_native as native


pytestmark = pytest.mark.nogpu


@pytest.fixture
def library_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(native, "_ROOT", tmp_path)
    native._library.cache_clear()
    yield tmp_path
    native._library.cache_clear()


@pytest.mark.parametrize("suffix", [".dll", ".so"])
@pytest.mark.parametrize("release_gil,loader", [(False, "PyDLL"), (True, "CDLL")])
def test_bind_once(library_dir, monkeypatch, suffix, release_gil, loader):
    paths = []
    entry = SimpleNamespace()

    def open_library(path):
        paths.append(path)
        return SimpleNamespace(first=entry, second=SimpleNamespace())

    monkeypatch.setattr(native, "_SUFFIX", suffix)
    monkeypatch.setattr(ctypes, loader, open_library)
    args = [ctypes.c_void_p, ctypes.c_int]
    assert native.bind("sample", "first", args, release_gil=release_gil) is entry
    assert entry.argtypes == args
    assert entry.restype == ctypes.c_int
    assert native.bind("sample", "second", [], release_gil=release_gil) is not None
    assert paths == [str(library_dir / ("sample" + suffix))]


def test_missing_library_warns_only_once(library_dir):
    with pytest.warns(RuntimeWarning, match="could not load") as events:
        assert native.bind("early", "combine", []) is None
        assert native.bind("early", "write_out", []) is None
    assert len(events) == 1


def test_old_library_without_attention(monkeypatch):
    monkeypatch.setattr(native, "_library", lambda *args: SimpleNamespace())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert native.bind("early", "read_attention", [], optional=True) is None
    with pytest.warns(RuntimeWarning, match="write_out"):
        assert native.bind("early", "write_out", []) is None


@pytest.mark.filterwarnings("ignore:Nova could not load:RuntimeWarning")
def test_missing_helpers_preserve_the_normal_paths(monkeypatch):
    from exllamav3.modules import nemo_decode, nemo_square, nova_residual, nova_rows

    # These modules may have been imported already with local kernels enabled.
    monkeypatch.setattr(nemo_decode, "combine", None)
    monkeypatch.setattr(nemo_square, "_fn", None)
    monkeypatch.setattr(nova_residual, "_fn", None)
    monkeypatch.setattr(nova_rows, "_op", None)
    assert nemo_decode.short_block(None, None, {}) is None
    assert nemo_square.fused(3, lambda x: x * x) == 9
    assert nova_residual.update_norm(None, None, None, None, None, None, {}) is None
    assert not nova_rows.scatter_ok(None, None, None, None, None, 1, 1)
