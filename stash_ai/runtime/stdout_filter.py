"""Scoped filtering for libraries that print notices directly to stdout."""
from contextlib import contextmanager, redirect_stdout
import sys
from threading import RLock, get_ident

from .cleanup import cleanup


# redirect_stdout changes a process-wide attribute. All model loaders must take
# the same lock before reading sys.stdout and hold it through restoration.
_redirect_lock = RLock()


class _FilteredOutput:
    def __init__(self, stream, notice):
        self.stream, self.notice = stream, notice
        self.owner = get_ident()
        self.pending = ''

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        if get_ident() != self.owner:
            return self.stream.write(text)
        # print() writes the message and newline separately.
        *lines, self.pending = (self.pending + text).split('\n')
        for line in lines:
            if line.removesuffix('\r') != self.notice:
                self.stream.write(line + '\n')
        return len(text)

    def drain(self):
        if self.pending:
            self.stream.write(self.pending)
            self.pending = ''

    def flush(self):
        if get_ident() == self.owner:
            self.drain()
        self.stream.flush()


@contextmanager
def suppress_stdout_line(notice):
    """Omit one exact line on the calling thread, leaving other writers alone."""
    with _redirect_lock:
        if sys.stdout is None:
            yield
            return
        output = _FilteredOutput(sys.stdout, notice)
        try:
            with redirect_stdout(output):
                yield
        finally:
            # Libraries may retain the proxy after the redirect. Forward their
            # writes and drain only our partial line, never the global stream.
            output.owner = None
            if output.pending:
                cleanup([('write partial stdout diagnostic', output.drain)])
