"""NVIDIA device and process VRAM readings without initializing CUDA."""
from contextlib import contextmanager
import os
import subprocess

from .windows_gpu_memory import process_memory as windows_process_memory


class NvidiaMemory:
    def __init__(self, nvml):
        self.nvml = nvml
        self.devices = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]

    def memory_info(self):
        for device in self.devices:
            try:
                yield self.nvml.nvmlDeviceGetMemoryInfo(device)
            except self.nvml.NVMLError:
                yield None

    def process_readings(self, pids):
        """An empty list means no listed PID matched. None means the counter failed."""
        used = []
        for device in self.devices:
            try:
                processes = self.nvml.nvmlDeviceGetComputeRunningProcesses(device)
            except self.nvml.NVMLError:
                return None
            for process in processes:
                if process.pid in pids:
                    value = process.usedGpuMemory
                    if value is None or not 0 <= value < 2**64 - 1:
                        return None  # WDDM can withhold per-PID usage.
                    used.append(value)
        return used

    def read(self, pids):
        """Aggregate gauges used by the command profiler."""
        values = {}
        if self.devices:
            memory = list(self.memory_info())
            if all(info is not None for info in memory):
                values['nvml_device_used_bytes'] = sum(info.used for info in memory)
            readings = self.process_readings(pids)
            if readings is not None:
                values['nvml_compute_process_bytes'] = sum(readings)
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


def smi_rows(executable, query):
    if executable is None:
        return []
    try:
        result = subprocess.run([executable, query, '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=2, check=True)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return [line.strip().split(',') for line in result.stdout.splitlines()]


def smi_process_bytes(executable, pid):
    values = []
    for row in smi_rows(executable, '--query-compute-apps=pid,used_gpu_memory'):
        if len(row) == 2 and row[0].strip() == str(pid):
            if not row[1].strip().isdecimal():
                return None
            values.append(int(row[1]) << 20)
    return sum(values) if values else None


def smi_devices(executable):
    devices = {}
    for row in smi_rows(executable, '--query-gpu=index,memory.used,memory.total'):
        if len(row) == 3 and all(field.strip().isdecimal() for field in row):
            index, used, total = map(int, row)
            if 0 <= used <= total and total:
                devices[str(index)] = dict(used_bytes=used << 20, total_bytes=total << 20)
    return devices


@contextmanager
def driver_reader(executable):
    """Keep the native counters open for this run and fill unsupported readings separately."""
    pid = os.getpid()
    with nvidia_memory() as gpu, windows_process_memory(empty=None) as windows:
        device_count = len(gpu.devices) if gpu is not None else 0
        def read():
            devices = {}
            readings = None
            if device_count:
                for index, info in enumerate(gpu.memory_info()):
                    if info is not None and 0 <= info.used <= info.total and info.total:
                        devices[str(index)] = dict(used_bytes=info.used, total_bytes=info.total)
                readings = gpu.process_readings({pid})
            if not device_count or len(devices) < device_count:
                for index, memory in smi_devices(executable).items():
                    devices.setdefault(index, memory)
            process = sum(readings) if readings else None
            if process is None and windows is not None:
                try:
                    process = windows({pid})
                except (OSError, ValueError):
                    pass
            if process is None and readings is None:
                process = smi_process_bytes(executable, pid)
            return devices, process
        yield read
