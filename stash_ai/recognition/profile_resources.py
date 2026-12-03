"""OS measurements for opt-in stage profiles. All sizes are bytes."""
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
import stat
from time import monotonic

from .gpu_memory import torch_memory
from .live_resources import file_size


class NvidiaMemory:
    """NVML includes CUDA clients such as ONNX Runtime as well as PyTorch."""
    def __init__(self, nvml):
        self.nvml = nvml
        self.devices = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]

    def read(self, pids):
        device_used, process_used = 0, 0
        device_known = process_known = bool(self.devices)
        for device in self.devices:
            try:
                device_used += self.nvml.nvmlDeviceGetMemoryInfo(device).used
            except self.nvml.NVMLError:
                device_known = False
            try:
                for process in self.nvml.nvmlDeviceGetComputeRunningProcesses(device):
                    if process.pid in pids:
                        used = process.usedGpuMemory
                        if used is None or not 0 <= used < 2**64 - 1:
                            process_known = False  # For example, WDDM may withhold per-PID usage.
                        else:
                            process_used += used
            except self.nvml.NVMLError:
                process_known = False
        values = {}
        if device_known:
            values['nvml_device_used_bytes'] = device_used
        if process_known:
            values['nvml_compute_process_bytes'] = process_used
        return values


@contextmanager
def nvidia_memory():
    try:
        import pynvml
    except ImportError:
        yield None
        return
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        yield None
        return
    try:
        try:
            gpu = NvidiaMemory(pynvml)
        except pynvml.NVMLError:
            gpu = None
        yield gpu
    finally:
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass


def scratch_file_bytes(root):
    """Scan only this invocation's private scratch tree with bounded probe work."""
    deadline = monotonic() + 0.025
    pending, hardlinks = [root], set()
    size = entries = 0
    try:
        while pending:
            with os.scandir(pending.pop()) as directory:
                for entry in directory:
                    entries += 1
                    if entries > 4096 or monotonic() > deadline:
                        return None
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(entry.path)
                    elif stat.S_ISREG(info.st_mode):
                        if info.st_nlink > 1 and info.st_ino:
                            key = info.st_dev, info.st_ino
                            if key in hardlinks:
                                continue
                            hardlinks.add(key)
                        size += info.st_size
    except OSError:
        return None
    return size


class ResourceProbe:
    def __init__(self, database, gpu, windows_memory=None, *, include_scratch=True):
        import psutil
        self.psutil = psutil
        self.root = psutil.Process()
        self.database_files = [Path(str(database) + suffix) for suffix in ('', '-wal', '-shm', '-journal')]
        self.gpu = gpu
        self.windows_memory = windows_memory
        self.include_scratch = include_scratch
        self.next_scratch = 0.
        self.previous = None

    def read(self):
        """Return point-in-time gauges and counter deltas since the previous read."""
        ps = self.psutil
        try:
            processes = [self.root, *self.root.children(recursive=True)]
        except ps.Error:
            processes = [self.root]
        pids = {proc.pid for proc in processes}
        current, gauges = {}, {}
        rss = 0
        resident_count = 0
        for proc in processes:
            try:
                with proc.oneshot():
                    identity = (proc.pid, proc.create_time())
                    counters = current[identity] = {}
                    try:
                        rss += proc.memory_info().rss
                        resident_count += 1
                        cpu = proc.cpu_times()
                        counters['cpu_seconds'] = cpu.user + cpu.system
                        if ps.LINUX:
                            counters['cpu_seconds'] += cpu.children_user + cpu.children_system
                    except (ps.Error, OSError):
                        pass
                    try:
                        io = proc.io_counters()
                        counters.update(read_bytes=io.read_bytes, write_bytes=io.write_bytes)
                    except (ps.Error, AttributeError, OSError):
                        pass
            except (ps.Error, OSError):
                continue
        if resident_count:
            gauges.update(rss_bytes=rss, processes=resident_count)
        delta = self.counter_delta(current)
        try:
            gauges['database_file_bytes'] = sum(file_size(path) for path in self.database_files)
        except OSError:
            pass
        if self.include_scratch and monotonic() >= self.next_scratch:
            root = os.environ.get('RECOGNITION_WORK_ROOT')
            if root:
                self.next_scratch = monotonic() + 2.
                size = scratch_file_bytes(root)
                if size is not None:
                    gauges['scratch_file_bytes'] = size
        if self.gpu is not None:
            gauges.update(self.gpu.read(pids))
        if self.windows_memory is not None:
            dedicated = self.windows_memory(pids)
            if dedicated is not None:
                gauges['windows_dedicated_gpu_bytes'] = dedicated
        try:
            memory = torch_memory()
            if memory is not None:
                gauges.update(torch_allocated_bytes=memory['allocated_bytes'],
                              torch_reserved_bytes=memory['reserved_bytes'])
        except (RuntimeError, OSError):
            pass
        return gauges, delta

    def counter_delta(self, current):
        if self.psutil.LINUX:
            # /proc/PID/io includes waited-for children. Once a child is reaped
            # its bytes move to the parent, so compare tree totals on Linux.
            totals = Counter()
            for counters in current.values():
                totals.update(counters)
            current = {'tree': totals}
        delta = {}
        if self.previous is not None:
            for identity, counters in current.items():
                previous = self.previous.get(identity)
                for key, value in counters.items():
                    # Newly observed children contribute their counters since birth.
                    # A previously unavailable counter needs a fresh baseline.
                    if previous is None or key in previous:
                        change = value - (previous[key] if previous is not None else 0)
                        delta[key] = delta.get(key, 0) + max(0, change)
        # Keep a live process's last successful read across transient access failures.
        previous = self.previous or {}
        self.previous = {}
        for identity, counters in current.items():
            saved = previous.get(identity, {})
            for key, value in counters.items():
                saved[key] = max(value, saved.get(key, 0))
            self.previous[identity] = saved
        return delta


@contextmanager
def resources(database, *, include_scratch):
    from .windows_gpu_memory import process_memory
    with nvidia_memory() as gpu, process_memory() as windows_memory:
        yield ResourceProbe(database, gpu, windows_memory, include_scratch=include_scratch)
