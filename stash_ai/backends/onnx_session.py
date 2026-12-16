"""ONNX provider selection, session setup and input/output inspection."""
from __future__ import annotations

import os
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from threading import RLock, get_ident

from stash_ai.runtime.console import external_console_output


_TORCH_PRELOAD_NOTICE = "Skip loading CUDA and cuDNN DLLs since torch is imported."
_preload_lock = RLock()


class _PreloadOutput:
    """Keep ORT diagnostics, omitting only its redundant torch preload notice."""

    def __init__(self, stream):
        self.stream, self.thread = stream, get_ident()
        self.pending = ""

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        if get_ident() != self.thread:
            return self.stream.write(text)
        # print() writes the message and newline separately.
        self.pending += text
        while "\n" in self.pending:
            line, _, self.pending = self.pending.partition("\n")
            if line.removesuffix("\r") != _TORCH_PRELOAD_NOTICE:
                self.stream.write(line + "\n")
        return len(text)

    def flush(self):
        if get_ident() == self.thread and self.pending:
            self.stream.write(self.pending)
            self.pending = ""
        self.stream.flush()


@dataclass(frozen=True)
class _OnnxModelIO:
    input_name: str
    output_name: str
    mask_name: str | None
    fixed_batch: int | None
    output_count: int
    output_indices: tuple[int, ...] | None
    size: int
    batch_size: int


def _execution_providers(ort, settings):
    available = ort.get_available_providers()
    use_cuda = settings.device != "cpu" and "CUDAExecutionProvider" in available
    if settings.device == "cuda" and not use_cuda:
        raise RuntimeError(
            "CUDA provider unavailable. Install onnxruntime-gpu (not both ORT packages)."
        )
    if use_cuda:
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
        # stdout is process-wide; serialize redirects from model workers while
        # forwarding their unrelated output and retaining all preload errors.
        with _preload_lock, external_console_output():
            output = _PreloadOutput(sys.stdout) if sys.stdout is not None else None
            with redirect_stdout(output):
                try:
                    ort.preload_dlls()
                finally:
                    if output is not None:
                        output.flush()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_cuda else ["CPUExecutionProvider"]
    )
    return providers, use_cuda


def _create_session(ort, settings, providers, profile_prefix=None):
    path = str(settings.model_dir / "model.onnx")
    if settings.source.key != "oppai":
        if profile_prefix is not None:
            options = ort.SessionOptions()
            options.enable_profiling = True
            options.profile_file_prefix = profile_prefix
            return ort.InferenceSession(path, sess_options=options, providers=providers)
        return ort.InferenceSession(path, providers=providers)

    # Author's workaround: full optimization can insert unsupported
    # MemcpyToHost nodes on the bool padding-mask path in some ORT builds.
    last_error = None
    for level in (
        ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    ):
        options = ort.SessionOptions()
        if profile_prefix is not None:
            options.enable_profiling = True
            options.profile_file_prefix = profile_prefix
        options.graph_optimization_level = level
        options.intra_op_num_threads = min(os.cpu_count() or 2, 8)
        try:
            return ort.InferenceSession(path, sess_options=options, providers=providers)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(
        "OppaiOracle ONNX initialization failed at both supported optimization levels."
    ) from last_error


def _open_session(ort, settings, *, profile_prefix=None):
    providers, use_cuda = _execution_providers(ort, settings)
    try:
        session = _create_session(ort, settings, providers, profile_prefix)
    except Exception:
        if settings.device != "auto" or not use_cuda:
            raise
        with external_console_output():
            print(f"{settings.source.title}: CUDA initialization failed; using CPU.")
        session = _create_session(ort, settings, ["CPUExecutionProvider"], profile_prefix)

    active = session.get_providers()
    if settings.device == "cuda" and "CUDAExecutionProvider" not in active:
        raise RuntimeError(
            "Requested CUDA, but ONNX Runtime initialized only CPU. Check CUDA/cuDNN DLLs."
        )
    device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
    return session, device


def _image_input(inputs, settings):
    if settings.source.key == "oppai":
        by_name = {value.name: value for value in inputs}
        if len(inputs) != 2 or set(by_name) != {"pixel_values", "padding_mask"}:
            raise ValueError(
                "OppaiOracle requires pixel_values and padding_mask ONNX inputs."
            )
        inp, mask = by_name["pixel_values"], by_name["padding_mask"]
        if (
            mask.type != "tensor(bool)"
            or list(mask.shape[1:]) != [448, 448]
            or mask.shape[0] != inp.shape[0]
        ):
            raise ValueError(
                "OppaiOracle padding_mask must be bool [batch, 448, 448], "
                "matching the image batch."
            )
        return inp, mask.name
    if len(inputs) != 1:
        raise ValueError(f"{settings.source.title}: expected one image input.")
    return inputs[0], None


def _output_mapping(vocabulary, out):
    output_count = (
        vocabulary.output_count
        if vocabulary.output_count is not None
        else len(vocabulary.labels)
    )
    output_indices = vocabulary.output_indices
    if output_indices is not None and (
        len(output_indices) != len(vocabulary.labels)
        or len(set(output_indices)) != len(vocabulary.labels)
        or any(type(index) is not int or not 0 <= index < output_count for index in output_indices)
    ):
        raise ValueError("Invalid vocabulary-to-output index mapping.")
    if isinstance(out.shape[1], int) and out.shape[1] != output_count:
        raise ValueError("ONNX output size does not match the vocabulary.")
    return output_count, output_indices


def _inspect_model(session, settings, vocabulary):
    inputs, outputs = session.get_inputs(), session.get_outputs()
    inp, mask_name = _image_input(inputs, settings)
    if len(outputs) != 1 or inp.type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise ValueError(
            f"{settings.source.title}: expected one float32 image input and one tag output."
        )

    out = outputs[0]
    if settings.source.key == "oppai" and out.name != "probabilities":
        raise ValueError(
            "OppaiOracle requires the probabilities output (sigmoid already in the graph)."
        )
    if len(inp.shape) != 4 or len(out.shape) != 2:
        raise ValueError("ONNX dimensions do not match this tagger adapter.")

    expected = (
        [448, 448, 3]
        if settings.source.key == "wd"
        else [3, vocabulary.image_size, vocabulary.image_size]
    )
    if list(inp.shape[1:]) != expected:
        raise ValueError(
            f"Unexpected ONNX input shape {inp.shape}; expected [batch, {expected}]."
        )

    output_count, output_indices = _output_mapping(vocabulary, out)
    fixed_batch = (
        inp.shape[0]
        if isinstance(inp.shape[0], int) and inp.shape[0] > 0
        else None
    )
    size = 448 if settings.source.key == "wd" else vocabulary.image_size
    batch_size = (
        min(settings.batch_size, fixed_batch)
        if fixed_batch else settings.batch_size
    )
    return _OnnxModelIO(
        inp.name,
        out.name,
        mask_name,
        fixed_batch,
        output_count,
        output_indices,
        size,
        batch_size,
    )
