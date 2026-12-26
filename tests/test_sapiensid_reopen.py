"""Reopening the model after the sequential encoder pass must use the same sources."""
from contextlib import contextmanager
import importlib
import sys
from types import ModuleType

import pytest

from stash_ai.recognition.sapiensid_loading import source_imports


@contextmanager
def namespaces():
    def owned(name):
        return name.split('.')[0] in ('src', 'general_utils')

    saved = {k: v for k, v in sys.modules.copy().items() if owned(k)}
    try:
        for k in saved:
            del sys.modules[k]
        yield
    finally:
        for k in tuple(sys.modules):
            if owned(k):
                del sys.modules[k]
        sys.modules.update(saved)


def checkout(root):
    package = root / 'tasks/sapiensID/src/models'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('from general_utils import img_utils\n')
    helpers = root / 'general_utils'
    helpers.mkdir()
    (helpers / 'img_utils.py').write_text('origin = "expected"\n')
    return root.resolve()


@pytest.mark.parametrize('regular', [False, True])
def test_sequential_reopen_with_unrelated_source_directory(tmp_path, monkeypatch, regular):
    root = checkout(tmp_path / 'model')
    for name in ('src', 'general_utils'):
        folder = tmp_path / name
        folder.mkdir()
        if regular:
            (folder / '__init__.py').write_text('raise AssertionError("unrelated package")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    before = sys.path.copy()
    with namespaces():
        for _ in range(2):
            with source_imports(root):
                package = importlib.import_module('src.models')
                assert package.img_utils.origin == 'expected'
            assert sys.path == before
            assert list(sys.modules['src'].__path__) == [str(root / 'tasks/sapiensID/src')]
            assert list(sys.modules['general_utils'].__path__) == [str(root / 'general_utils')]


@pytest.mark.parametrize('name', ['src', 'src.models', 'general_utils'])
def test_foreign_import_still_blocks_open(tmp_path, name):
    root = checkout(tmp_path / 'model')
    with namespaces():
        other = sys.modules[name] = ModuleType(name)
        other.__file__ = str(tmp_path / 'foreign.py')
        with pytest.raises(RuntimeError, match='foreign Python package'):
            with source_imports(root):
                pytest.fail('must not accept a preloaded foreign package')
        assert sys.modules[name] is other


def test_reopen_different_checkout_is_rejected(tmp_path):
    a, b = [checkout(tmp_path / name) for name in ('a', 'b')]
    with namespaces():
        with source_imports(a):
            importlib.import_module('src.models')
        with pytest.raises(RuntimeError, match='foreign Python package'):
            with source_imports(b):
                pytest.fail('must not mix two model trees')


def test_failed_open_leaves_no_unused_roots(tmp_path):
    with namespaces():
        with pytest.raises(ImportError):
            with source_imports(checkout(tmp_path)):
                importlib.import_module('src.not_in_checkpoint')
        assert 'src' not in sys.modules and 'general_utils' not in sys.modules
