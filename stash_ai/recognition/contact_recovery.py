"""Explicit two-subject recovery on original cue images."""

from dataclasses import replace
from . import contact_proposals as proposals
from . import contact_tracks as tracks


class Engine:
    """Private model instances. Do not share hooks with run or tuning threads."""

    def __init__(self, config, *, single=False):
        from .config import plain
        from .mask_backends import load
        from .sapiensid_inference import resolve_device

        device = resolve_device(config.data["models"]["device"])

        def segmenter(name):
            data = plain(config.data)
            data["sapiensid"]["pose"]["refinement"].update(
                backend=name,
                min_mask_score=0.1,
                rf_mask_first=True,
                rf_soft_masks=False,
            )
            return load(replace(config, data=data), device, name)

        self.primary = segmenter("rfdetr_seg_large")
        self.secondary = None if single else segmenter("rfdetr_seg_2xlarge")

    def prepare(self, image):
        import numpy as np
        import torch

        maps = []

        def capture(_, args, output):
            if len(output) < 2:
                raise RuntimeError("RF-DETR contact encoder is missing spatial maps")
            maps.append(
                np.stack(
                    [
                        v[0].detach().to(device="cpu", dtype=torch.float16).numpy()
                        for v in output[:2]
                    ]
                )
            )

        primary = "rfdetr_seg_large"
        handle = self.primary.model.backbone[0].encoder.register_forward_hook(capture)
        try:
            pool = proposals.from_segmenter(self.primary, image, primary, 0)
        finally:
            handle.remove()
        if len(maps) != 1:
            raise RuntimeError("expected one upright RF-DETR encoder pass")
        pool.extend(proposals.from_segmenter(self.primary, image, primary, 1))
        if self.secondary is not None:
            pool.extend(
                proposals.from_segmenter(self.secondary, image, "rfdetr_seg_2xlarge", 0)
            )
        return tracks.prepare(image, proposals.rank(pool), maps[0])


def _images(args, config, services, provenance):
    from PIL import Image

    if args.frame:
        for index, path in enumerate(args.frame):
            with Image.open(path) as source, source.convert("RGB") as image:
                yield index, None, image
        return
    from .detection_session import open_scene, read_cue
    from .run import Services

    with open_scene(services or Services(), config, args.scene_id) as source:
        if getattr(args, "link_retained", False):
            provenance["input_sha"] = source.fingerprint
        for index in args.cue_index:
            frame = read_cue(source, args.scene_id, index)
            with frame.image as original, original.convert("RGB") as image:
                yield index, float(frame.cue.start), image


def _region(r, track):
    import base64

    return dict(
        track=track,
        bounds=r.bounds,
        view=r.view,
        instance=r.instance,
        score=r.score,
        mask=base64.b64encode(r.packed).decode("ascii"),
    )


def _options(frame):
    # Store each native mask once even when many alternate pairs use it.
    proposals = []
    pairs = []
    index = {}
    for pair in frame.pairs:
        ids = []
        for region in pair.regions:
            if region.key not in index:
                index[region.key] = len(proposals)
                proposals.append(_region(region, None))
            ids.append(index[region.key])
        pairs.append(ids)
    return dict(proposals=proposals, pairs=pairs)


def pixel_key(image):
    from hashlib import sha256

    h = sha256(str(image.size).encode("ascii"))
    h.update(image.tobytes())
    return h.hexdigest()


def recover(images, engine, *, previews=None):
    rows = []
    frames = []
    seen = set()
    for index, seconds, image in images:
        if len(rows) >= 12:
            raise ValueError("too many contact frames")
        if previews is not None:
            from .contact_clip_review import capture

            previews.append(capture(image))
        digest = pixel_key(image)
        row = dict(
            cue=index, seconds=seconds, size=image.size, pixels=digest, regions=[]
        )
        if digest in seen:
            row.update(status="duplicate")
            frames.append(None)
        else:
            frames.append(engine.prepare(image))
            if previews is not None and frames[-1] is not None:
                row["options"] = _options(frames[-1])
            seen.add(digest)
        rows.append(row)
    for row, decision in zip(rows, tracks.assign(frames), strict=True):
        if decision is None:
            row.setdefault("status", "no_pair")
            continue
        row.update(
            status=decision.status,
            rank=decision.rank,
            margin=decision.margin,
            reconsidered=decision.refined,
            contact_retry=decision.contact_retry,
            color_retry=decision.color_retry,
            endpoint_retry=decision.endpoint_retry,
            imbalance_retry=decision.imbalance_retry,
            disconnected=decision.pair.contact == 0 and decision.pair.box_iou == 0,
            overlap=decision.pair.overlap,
        )
        row["regions"] = [
            _region(region, i if decision.status == "candidate" else None)
            for i, region in enumerate(decision.ordered)
        ]
    return rows


def execute(args, config, services=None):
    from contextlib import closing
    import json
    from .mask_backends import model_contract

    if getattr(args, "link_retained", False) and args.frame:
        raise ValueError("--link-retained requires a VTT scene")
    if args.frame and args.cue_index is not None:
        raise ValueError("--cue-index requires --scene-id")
    selected = args.frame or args.cue_index or []
    if not 2 <= len(selected) <= 12 or len(set(selected)) != len(selected):
        raise ValueError("select 2 to 12 distinct frames or VTT indices")
    if args.cue_index and min(args.cue_index) < 0:
        raise ValueError("invalid VTT index")
    if args.output.exists():
        raise FileExistsError(args.output)
    review = getattr(args, "review_html", None)
    if review is not None and (
        review.exists()
        or review.resolve() == args.output.resolve()
        or not review.parent.is_dir()
    ):
        raise ValueError(
            "--review-html requires a separate new file under an existing directory"
        )
    previews = [] if review is not None else None
    engine = Engine(config, single=args.single_model)
    provenance = {}
    with closing(_images(args, config, services, provenance)) as source:
        rows = recover(source, engine, previews=previews)
    models = ["rfdetr_seg_large"]
    if not args.single_model:
        models.append("rfdetr_seg_2xlarge")
    result = dict(
        format="contact-tracks-v1",
        scene=args.scene_id,
        scope="clip_candidates",
        models=[model_contract(m) for m in models],
        frames=rows,
    )
    if "input_sha" in provenance:
        from .contact_retained import link

        result["retained"] = link(config, args.scene_id, provenance["input_sha"], rows)
    from .contact_clip_review import warnings, render

    result["review"] = warnings(result)
    content = json.dumps(result, allow_nan=False, ensure_ascii=True, indent=2)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(content + "\n")
    if review is not None:
        html = render(result, previews)
        with review.open("x", encoding="utf-8") as file:
            file.write(html)
    if result["review"]:
        print("Review suggested for " + ", ".join(result["review"]))
    candidates = sum(r["status"] == "candidate" for r in rows)
    print(
        f"Contact recovery proposed two tracks in {candidates}/{len(rows)} frames. Review {args.output}"
    )
    return 0


def after_run(args, config, services):
    """Wait for normal model cleanup before opening the optional secondary pass."""
    from types import SimpleNamespace
    import sys

    options = SimpleNamespace(
        scene_id=args.scene_id[0],
        frame=None,
        cue_index=args.contact_cue,
        output=args.contact_output,
        single_model=False,
        link_retained=True,
    )
    try:
        return execute(options, config, services)
    except Exception:
        print(
            "Recognition completed. Retry the separate contact pass with recognition contact-recover --link-retained.",
            file=sys.stderr,
        )
        raise
