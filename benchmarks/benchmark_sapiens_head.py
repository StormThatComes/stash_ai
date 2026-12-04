"""Export and compare a terminal COCO17 projection on real RGB person crops."""
import argparse
import json
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image

from stash_ai.recognition import sapiens_pose_registry as registry
from stash_ai.recognition.sapiens_pose import asset
from stash_ai.recognition.sapiens_pose_geometry import decode, prepare


def compact(model):
    """Prune only independent output filters of a proven terminal convolution."""
    import torch
    frozen = torch.jit.freeze(model.eval(), optimize_numerics=False)
    graph = frozen.graph
    node = next(graph.outputs()).node()
    kind = node.kind()
    if kind == 'aten::_convolution' and node.inputsAt(6).toIValue() is False:
        groups = node.inputsAt(8).toIValue()
    elif kind == 'aten::conv2d':
        groups = node.inputsAt(6).toIValue()
    else:
        raise ValueError(f'Unsupported Sapiens output operator {kind}.')
    weight = node.inputsAt(1).toIValue()
    if groups != 1 or not isinstance(weight, torch.Tensor) or weight.ndim != 4 or weight.shape[0] != 308:
        raise ValueError('Expected an ungrouped terminal 308-channel convolution.')
    with graph.insert_point_guard(node):
        for index in (1, 2):
            parameter = node.inputsAt(index)
            if parameter.node().kind() != 'prim::Constant':
                raise ValueError('Expected frozen output weights and bias.')
            value = parameter.toIValue()
            if value is not None:
                selected = value[list(registry.COCO17_INDICES)].contiguous()
                node.replaceInput(index, graph.insertConstant(selected))
    torch._C._jit_pass_dce(graph)
    graph.lint()
    return frozen


def forward(path, crops, device, channels, repetitions):
    import torch
    model = torch.jit.load(str(path), map_location=device).eval()
    tensor = torch.from_numpy(np.stack([crop for crop, _, _ in crops])).to(device)
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    times = []
    with torch.inference_mode():
        for trial in range(repetitions + 1):
            sync()
            start = perf_counter()
            output = model(tensor)
            sync()
            if trial:
                times.append(perf_counter() - start)
            if tuple(output.shape) != (len(crops), channels, *reversed(registry.HEATMAP_SIZE)):
                raise ValueError('Unexpected heatmap shape.')
            if trial == repetitions:
                maps = output if channels == 17 else output[:, registry.COCO17_INDICES]
                return maps.float().cpu().numpy(), median(times)
            del output


def compare(original, candidate, crops, device, repetitions):
    import torch
    reference, baseline = forward(original, crops, device, 308, repetitions)
    actual, elapsed = forward(candidate, crops, device, 17, repetitions)
    torch.testing.assert_close(torch.from_numpy(actual), torch.from_numpy(reference), rtol=1e-5, atol=1e-6)
    max_delta = 0.
    for expected, observed, (_, center, scale) in zip(reference, actual, crops):
        points, scores = decode(expected, center, scale)
        new_points, new_scores = decode(observed, center, scale)
        np.testing.assert_array_equal(scores > 0, new_scores > 0)
        np.testing.assert_allclose(new_points, points, rtol=0, atol=.01)
        np.testing.assert_allclose(new_scores, scores, rtol=1e-5, atol=1e-6)
        max_delta = max(max_delta, float(np.max(np.abs(points-new_points))))
    return dict(people=len(crops), full_forward_s=baseline, compact_forward_s=elapsed,
                max_keypoint_delta_px=max_delta)


def main():
    import torch
    from stash_ai.recognition.config import load
    from stash_ai.recognition.sapiensid_inference import resolve_device
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--crop', required=True, type=Path, action='append', help='Repeat for each person in the test batch.')
    parser.add_argument('--export', type=Path, help='Keep the verified compact TorchScript archive here.')
    parser.add_argument('--repetitions', type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error('--repetitions must be positive')
    if args.export and args.export.exists():
        parser.error('--export requires a new output path')
    config = load(args.config)
    device = torch.device(resolve_device(config.data['models']['device']))
    path = asset(config)
    crops = []
    for file in args.crop:
        with Image.open(file) as image:
            crops.append(prepare(image, (0, 0, image.width, image.height)))
    with tempfile.TemporaryDirectory(dir=args.export.parent if args.export else None) as directory:
        candidate = Path(directory) / 'coco17.pt'
        compact(torch.jit.load(str(path), map_location='cpu')).save(str(candidate))
        result = compare(path, candidate, crops, device, args.repetitions)
        if args.export:
            # Atomically publish only a verified file, without replacing an existing one.
            import os
            os.link(candidate, args.export)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
