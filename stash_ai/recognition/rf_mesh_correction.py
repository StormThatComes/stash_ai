"""Prompt only displaced, high-confidence joints and validate against held-out landmarks."""
import numpy as np

from .rf_mesh_quality import COCO, scale


def prompts(session, rows, poses, confidence, boxes):
    import torch

    if confidence is None:
        return None
    xy = torch.as_tensor(np.stack([pose[0] for pose in poses]),
                         dtype=torch.float32, device=session.batch['img'].device)
    crop = session.model._full_to_crop(session.batch, xy) + .5
    inside = ((crop >= 0) & (crop <= 1)).all(-1).cpu().numpy()
    payload = crop.new_zeros((len(rows), 2, 3))
    payload[..., 2] = -2  # Meta's dummy prompt for unfilled positions.
    selected = []
    for i, (row, pose) in enumerate(zip(rows, poses, strict=True)):
        points, valid = pose
        indices = []
        if row.joints is not None and confidence[i] is not None:
            err = np.linalg.norm(row.joints - points, axis=1) / scale(boxes[i])
            reliable = valid & inside[i] & (confidence[i] >= .65)
            reliable[:5] = False
            if len(rows) == 2:
                other, measured = poses[1-i]
                distances = np.linalg.norm(points[:, None] - other[measured], axis=-1)
                reliable &= (distances > .035 * scale(boxes[i])).all(1)
            candidates = np.flatnonzero(reliable & (err > .055) & (err < .32))
            limit = max(0, min(2, int(valid.sum())-2))
            indices = sorted(candidates.tolist(), key=lambda k: -err[k] * confidence[i][k])[:limit]
            for j, k in enumerate(indices):
                payload[i, j, :2] = crop[i, k]
                payload[i, j, 2] = COCO[k]
        selected.append(indices)
    if any(selected):
        return payload, selected


def improved(before, after, pose, selected, box):
    if not selected or after.score is None or after.score < (before.score or 0.) + .01:
        return False
    points, held = pose[0], pose[1].copy()
    held[selected] = False
    if held.sum() < 2:
        return False
    delta = (np.linalg.norm(after.joints - points, axis=1)
             - np.linalg.norm(before.joints - points, axis=1)) / scale(box)
    return bool(delta[selected].mean() < -.01 and delta[held].mean() <= .005
                and delta[held].max() < .04)


def correct(session, outputs, groups, poses, confidence, boxes, allowance, reserve, evaluate, report):
    from .rf_mesh_review import score
    from .sam_3d_body_passes import unpack
    index = max(range(len(groups)), key=lambda j: score(groups[j]))
    baseline = groups[index]
    choice = prompts(session, baseline, poses, confidence, boxes)
    if choice is None:
        return
    payload, selected = choice
    if allowance.remaining < reserve + len(boxes) or not allowance.admit('rf_mesh_prompt', len(boxes)):
        report['mesh_prompt_skip'] = 'budget'
        return
    # run_keypoint_prompt mutates its output mapping. Keep the unprompted CPU fits.
    from .contact_profile import forward
    with forward('sam3d', getattr(payload, 'device', None)):
        output, _ = session.model.run_keypoint_prompt(session.batch, dict(outputs[index]), payload)
    trial = evaluate(unpack(output), baseline[0].source + '+points')
    used = [improved(old, new, pose, keys, box) for old, new, pose, keys, box in
            zip(baseline, trial, poses, selected, boxes, strict=True)]
    report['mesh_prompt'] = dict(joints=selected, accepted=used, scores=[c.summary() for c in trial])
    if any(used):
        groups.append([trial[i] if ok else baseline[i] for i, ok in enumerate(used)])
