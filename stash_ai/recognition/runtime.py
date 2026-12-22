"""One application ORT distribution and shared CUDA library/provider policy."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from importlib import metadata
from weakref import WeakValueDictionary
from .profiling import pipeline_stage
from types import SimpleNamespace

from stash_ai.backends.onnx_session import _execution_providers


def runtime(config):
    variants = []
    for name in ('onnxruntime', 'onnxruntime-gpu'):
        try:
            metadata.version(name)
            variants.append(name)
        except metadata.PackageNotFoundError:
            pass
    if len(variants) != 1:
        raise ValueError('Recognition requires exactly one application ONNX Runtime variant: CPU or GPU; do not install both.')
    import onnxruntime as ort
    available = ort.get_available_providers()
    if config.data['models']['device'] == 'cuda' and 'CUDAExecutionProvider' not in available:
        raise ValueError('Recognition requested CUDA but this runtime has no CUDA provider; install the GPU profile or set models.device: cpu.')
    if 'CPUExecutionProvider' not in available:
        raise ValueError('Recognition requires the supported ONNX Runtime CPU fallback.')
    try:
        providers, _ = _execution_providers(ort, SimpleNamespace(device=config.data['models']['device']))
    except Exception:
        if config.data['models']['device'] != 'auto' or 'CUDAExecutionProvider' not in available:
            raise
        providers = ['CPUExecutionProvider']
    return ort, providers


_live_cpu = ContextVar('recognition_live_cpu_sessions',default=None)


@contextmanager
def shared_cpu_sessions():
    # Keep no session alive after its owning model releases it. Never pool CUDA.
    token = _live_cpu.set(WeakValueDictionary())
    try:
        yield
    finally:
        _live_cpu.reset(token)


@pipeline_stage('onnx_session_create')
def session(config, model, *, runtime_info=None, cpu_fallback=True, cpu_threads=1, quiet_cuda_warnings=False):
    if type(cpu_threads) is not int or not 1<=cpu_threads<=16:
        raise ValueError('Recognition CPU session threads must be between one and sixteen.')
    ort, providers = runtime_info or runtime(config)
    live = _live_cpu.get()
    key = None
    if (live is not None and isinstance(model,bytes) and list(providers)==['CPUExecutionProvider']
            and config.data['models']['device']!='cuda'):
        from threading import get_ident
        key = (get_ident(),id(ort),sha256(model).digest(),cpu_threads,cpu_fallback)
        cached = live.get(key)
        if cached is not None:
            from .profiling import pipeline_count
            pipeline_count('onnx_session_reused')
            return cached,'cpu'

    def create(selected):
        # A CPU retry must not inherit CUDA-specific diagnostics or options.
        options = ort.SessionOptions()
        options.intra_op_num_threads = cpu_threads
        options.inter_op_num_threads = 1
        if quiet_cuda_warnings and 'CUDAExecutionProvider' in selected:
            options.log_severity_level = 3  # Native errors and fatal diagnostics remain visible.
        if config.data['models']['device'] == 'cuda' and not cpu_fallback:
            # Expression models require a fully CUDA-assigned graph.
            options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
            selected = [item for item in selected if item != 'CPUExecutionProvider']
        return ort.InferenceSession(model, sess_options=options, providers=selected)

    try:
        result = create(providers)
    except Exception:
        if config.data['models']['device'] != 'auto' or 'CUDAExecutionProvider' not in providers:
            raise
        result = create(['CPUExecutionProvider'])
    active = result.get_providers()
    device = 'cuda' if active and active[0] == 'CUDAExecutionProvider' else 'cpu'
    if config.data['models']['device'] == 'cuda' and device != 'cuda':
        result = None
        raise ValueError('Recognition CUDA initialization fell back to CPU; requested GPU was not met. Check CUDA/cuDNN libraries.')
    if key is not None and device=='cpu':
        try:
            live[key] = result
        except TypeError:
            pass  # Some runtime wrappers cannot be weakly referenced.
    return result, device
