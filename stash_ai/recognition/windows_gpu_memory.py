"""Read the Windows GPU Process Memory counter without starting a subprocess."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import sys


class CounterValue(ctypes.Structure):
    # The PDH_FMT_COUNTERVALUE union contains a LONGLONG with PDH_FMT_LARGE.
    _fields_ = [('status', wintypes.DWORD), ('large', ctypes.c_longlong)]


class CounterItem(ctypes.Structure):
    _fields_ = [('name', wintypes.LPWSTR), ('value', CounterValue)]


def dedicated_usage(items, pids, *, empty=0):
    total = None
    for item in items:
        parts = (item.name or '').split('_', 2)
        if len(parts) < 3 or parts[0] != 'pid' or not parts[1].isdigit() or int(parts[1]) not in pids:
            continue
        if item.value.status not in (0, 1) or item.value.large < 0:
            return None
        total = (total or 0) + item.value.large
    return empty if total is None else total


@contextmanager
def process_memory(*, empty=0):
    if sys.platform != 'win32':
        yield None
        return
    try:
        pdh = ctypes.WinDLL('pdh')
    except OSError:
        yield None
        return
    handle, dword = wintypes.HANDLE, wintypes.DWORD
    pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(handle)]
    pdh.PdhAddEnglishCounterW.argtypes = [handle, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(handle)]
    pdh.PdhCollectQueryData.argtypes = [handle]
    pdh.PdhCloseQuery.argtypes = [handle]
    query_array = pdh.PdhGetFormattedCounterArrayW
    query_array.argtypes = [handle, dword, ctypes.POINTER(dword), ctypes.POINTER(dword), ctypes.c_void_p]
    query_array.restype = dword
    query, counter = handle(), handle()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)):
        yield None
        return
    try:
        path = r'\GPU Process Memory(*)\Dedicated Usage'
        if pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter)):
            yield None
            return

        def read(pids):
            if pdh.PdhCollectQueryData(query):
                return None
            size, count = dword(), dword()
            # PDH_FMT_LARGE | PDH_FMT_NOSCALE returns the original byte count.
            args = counter, 0x0400 | 0x1000, ctypes.byref(size), ctypes.byref(count)
            if query_array(*args, None) != 0x800007D2 or not size.value:  # PDH_MORE_DATA
                return None
            data = ctypes.create_string_buffer(size.value)
            if query_array(*args, data):
                return None  # The instance set may have changed; retry on the next sample.
            items = ctypes.cast(data, ctypes.POINTER(CounterItem))
            return dedicated_usage((items[i] for i in range(count.value)), pids, empty=empty)
        yield read
    finally:
        pdh.PdhCloseQuery(query)
