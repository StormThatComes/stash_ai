"""Select independent output filters on a freshly loaded, verified Sapiens export."""
from .sapiens_pose_registry import COCO17_INDICES


def compact(model):
    """Keep weights registered so the existing model owner can park or move them."""
    import torch

    graph = model.inlined_graph
    root = next(graph.inputs())
    node = next(graph.outputs()).node()
    kind = node.kind()
    if kind == 'aten::_convolution' and node.inputsAt(6).toIValue() is False:
        groups = node.inputsAt(8).toIValue()
    elif kind == 'aten::conv2d':
        groups = node.inputsAt(6).toIValue()
    else:
        raise ValueError(f'Unsupported Sapiens output operator {kind}.')

    def path(value):
        names = []
        while value.node().kind() == 'prim::GetAttr':
            names.append(value.node().s('name'))
            value = value.node().inputsAt(0)
        return tuple(reversed(names)) if value == root else ()

    weight = path(node.inputsAt(1))
    if groups != 1 or not weight or weight[-1] != 'weight':
        raise ValueError('Expected an ungrouped terminal convolution with registered weights.')
    layer = model
    for name in weight[:-1]:
        layer = getattr(layer, name)
    if layer.weight.ndim != 4 or layer.weight.shape[0] != 308:
        raise ValueError('Expected 308 output filters.')
    parameters = {weight: 1}
    bias = node.inputsAt(2)
    if bias.node().kind() != 'prim::Constant' or bias.toIValue() is not None:
        bias_path = path(bias)
        if bias_path != (*weight[:-1], 'bias'):
            raise ValueError('Expected the bias of the terminal convolution.')
        parameters[bias_path] = 2

    # A shared head feeding another part of the graph cannot be pruned in place.
    blocks = [graph]
    while blocks:
        for op in blocks.pop().nodes():
            blocks.extend(op.blocks())
            if op.kind() == 'prim::GetAttr':
                offset = parameters.get(path(op.output()))
                if offset is not None and any(use.user != node or use.offset != offset for use in op.output().uses()):
                    raise ValueError('Sapiens output parameters are shared with an upstream operation.')
    with torch.no_grad():
        for names in parameters:
            tensor = getattr(layer, names[-1])
            selected = tensor[list(COCO17_INDICES)].contiguous()
            setattr(layer, names[-1], torch.nn.Parameter(selected, requires_grad=False))
    return model
