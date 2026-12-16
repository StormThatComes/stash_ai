"""Model loaders share one stdout redirect and leave other diagnostics visible."""
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import sys
from threading import Event

import pytest

from stash_ai.runtime.stdout_filter import suppress_stdout_line


def test_overlapping_filters_restore_stdout_and_forward_worker_output(capsys):
    original = sys.stdout
    waiting, entered = Event(), Event()

    def second_loader():
        print('first notice')  # Ordinary worker output must bypass the first filter.
        waiting.set()
        with suppress_stdout_line('second notice'):
            entered.set()
            print('second notice')
            print('second diagnostic')

    with ThreadPoolExecutor(1) as pool:
        with suppress_stdout_line('first notice'):
            first = sys.stdout
            future = pool.submit(second_loader)
            assert waiting.wait(5)
            assert not entered.wait(.1)
            assert sys.stdout is first
            print('first notice')
            print('first diagnostic')
        future.result(timeout=5)
    assert entered.is_set() and sys.stdout is original
    assert capsys.readouterr().out == 'first notice\nfirst diagnostic\nsecond diagnostic\n'


def test_exact_lines_nested_filters_and_retained_stream(capsys):
    with suppress_stdout_line('outer'):
        retained = sys.stdout
        retained.write('out')
        retained.write('er\r\nprefix outer\n')
        with suppress_stdout_line('inner'):
            print('inner')
            print('outer')
            print('inner suffix')
        assert sys.stdout is retained
        print('inner')
        print('partial', end='')
    retained.write(' outer\nouter\n')
    assert capsys.readouterr().out == 'prefix outer\ninner suffix\ninner\npartial outer\nouter\n'


def test_partial_diagnostic_cannot_replace_loader_error(monkeypatch):
    class BrokenOutput(StringIO):
        def write(self, text):
            raise BrokenPipeError('lost pipe')

    stream = BrokenOutput()
    monkeypatch.setattr(sys, 'stdout', stream)
    with pytest.raises(OSError, match='missing DLL') as caught:
        with suppress_stdout_line('notice'):
            print('partial', end='')
            raise OSError('missing DLL')
    assert sys.stdout is stream
    assert any('lost pipe' in note for note in caught.value.__notes__)


def test_no_console(monkeypatch):
    monkeypatch.setattr(sys, 'stdout', None)
    with suppress_stdout_line('notice'):
        print('notice')
    assert sys.stdout is None
