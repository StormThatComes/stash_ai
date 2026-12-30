"""Opt-in shadow evidence for deferred groups. No writes or authorization path."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable
import json
import numpy as np


@dataclass(frozen=True)
class Face:
    vector: object
    accepted: bool
    owned_landmarks: int
    owner_resolved: bool
    score: float
    query_only: bool = False

    def usable(self):
        return (
            self.owned_landmarks >= 3
            and self.owner_resolved
            and self.score > 0.55
            and not self.query_only
        )


@dataclass(frozen=True)
class Views:
    rgb: object
    masked: Callable | None
    geometry_digest: str
    mask_digest: str
    detector_score: float
    separated: bool = False
    faces: dict = field(default_factory=dict)
    owner_resolved: bool = True


def frame_views(people, rgb, encode_masked, detectors, head_error):
    """Build views from one frame. Detector entries are (Detection, vector, decision).
    The image loader is deferred. Unresolved or duplicated links are never votes.
    """
    from hashlib import sha256
    from .body_overlap import foreground_mask
    from .mask_cleanup import inside
    from .person_geometry import body_points
    from .sapiensid_backend import associate
    from collections import Counter

    result = []
    supports = [foreground_mask(p) for p in people]
    for i, person in enumerate(people):
        region = supports[i]
        ref = person.get("pose_refinement", {})
        packed = ref.get("overlap_mask")

        def compute(i=i, packed=packed):
            return encode_masked(i, packed)

        geometry = json.dumps(
            [person["bounds"], body_points(person)], allow_nan=False
        ).encode()
        result.append(
            Views(
                rgb[i],
                compute if region else None,
                sha256(geometry).hexdigest(),
                sha256(region[0].tobytes()).hexdigest() if region else "",
                person["score"],
                bool(ref.get("separated")),
                owner_resolved=not ref.get("mask_conflict"),
            )
        )
    for detector, entries in detectors.items():
        pool = [item for item in entries if item[0].score > 0.55]
        links = associate([entry[0] for entry in pool], people, head_error)
        counts = Counter(links)
        for i, (face, vec, decision) in zip(links, pool, strict=True):
            if i is None or vec is None or supports[i] is None:
                continue
            xy = np.asarray(face.landmarks)
            own = inside(supports[i][0], xy - people[i]["bounds"][:2])
            for j, region in enumerate(supports):
                if j != i and region is not None:
                    own &= ~inside(region[0], xy - people[j]["bounds"][:2])
            q = decision.get("quality") or {}
            result[i].faces[detector] = Face(
                vec,
                decision.get("rejected", "unknown") is None,
                int(own.sum()),
                counts[i] == 1 and not decision.get("disputed"),
                face.score,
                bool(
                    q.get("query_only")
                    or q.get("mesh_retry_query")
                    or q.get("small_face_query")
                ),
            )
    return result


def cosine(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        return None
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(norm) or norm <= 0:
        return None
    return float(np.clip((a @ b) / norm, -1, 1))


def quality(r):
    return json.loads(r["quality"])["quality"]


def frame(r):
    return (r["scan"], r["cue"])


class Audit:
    """One audit per replay. The adapter supplies the frozen encoder and crop identities."""

    def __init__(self, source, model, *, margin=0.03, face_floor=0.246071, charge=None):
        if not model or not 0 <= margin <= 2 or not -1 <= face_floor <= 1:
            raise ValueError("invalid contact audit settings")
        self.source, self.model, self.margin, self.face_floor = (
            source,
            model,
            margin,
            face_floor,
        )
        self.charge = charge
        self.records = []
        self.cache = {}
        self.calls = 0

    def vector(self, r, v, masked):
        if not masked:
            return v.rgb, "rgb"
        if v.masked is None:
            return v.rgb, "rgb_no_mask"
        pixel = quality(r).get("pixel_digest")
        if not pixel or not v.geometry_digest or not v.mask_digest:
            return None, "missing_digest"
        key = self.model, pixel, v.geometry_digest, v.mask_digest
        if key not in self.cache:
            self.cache[key] = v.masked()
            self.calls += 1
        return self.cache[key], ("separated" if v.separated else "validated_mask")

    def pair(self, a, b, rows, views, floor):
        result = dict(
            a=a["id"], b=b["id"], passes=False, faces={}, quality_votes=0, votes=0
        )
        if frame(a) == frame(b):
            return dict(result, reason="copresent")
        left, right = views[a["id"]], views[b["id"]]
        if not left or not right:
            return dict(result, reason="missing_view")
        if any(
            v.masked is None or not v.detector_score > 0.5 or not v.owner_resolved
            for v in (left, right)
        ):
            return dict(result, reason="unverified_owner_or_mask")
        for detector in sorted(left.faces.keys() & right.faces.keys()):
            x, y = left.faces[detector], right.faces[detector]
            value = cosine(x.vector, y.vector)
            ok = (
                value is not None
                and value >= self.face_floor
                and x.usable()
                and y.usable()
            )
            passed = ok and x.accepted and y.accepted
            result["faces"][detector] = dict(
                score=value,
                margin=None if value is None else value - self.face_floor,
                eligible=ok,
                accepted=passed,
            )
            result["votes"] += int(ok)
            result["quality_votes"] += int(passed)
        for masked in (False, True):
            detail = result["masked" if masked else "rgb"] = {}

            def get(r):
                return self.vector(r, views[r["id"]], masked)

            va, sa = get(a)
            vb, sb = get(b)
            if self.charge and not self.charge(a, b, reciprocal=True):
                return dict(result, reason="comparison_limit")
            score = cosine(va, vb)
            detail.update(score=score, sources=[sa, sb])
            if score is None or score < floor:
                return dict(result, reason="below_floor_or_unmeasured")
            for side, v, target in [("forward", va, b), ("reverse", vb, a)]:
                rivals = []
                for peer in rows:
                    if frame(peer) != frame(target) or peer["id"] == target["id"]:
                        continue
                    if not views.get(peer["id"]):
                        return dict(result, reason="unmeasured_rival")
                    vec, src = get(peer)
                    query = a if side == "forward" else b
                    if self.charge and not self.charge(query, peer):
                        return dict(result, reason="comparison_limit")
                    value = cosine(v, vec)
                    if value is None:
                        return dict(result, reason="unmeasured_rival")
                    rivals.append((value, str(peer["id"]), src))
                if not rivals:
                    return dict(result, reason="missing_rival")
                best, oid, src = max(rivals)
                detail[side] = dict(
                    rival=oid, score=best, margin=score - best, source=src
                )
            if min(detail[x]["margin"] for x in ("forward", "reverse")) < self.margin:
                return dict(result, reason="rival_margin")
        return dict(result, passes=True, reason=None)

    def evaluate(self, group, rows, settings, independent, birth_ready):
        from .person_anchor import body_gate
        from .contact_face_evidence import ownership_conflict

        voters = list(independent(group, settings))
        used = {frame(r) for r in voters}
        candidates = [r for r in rows if frame(r) in used]
        floor = settings["match_threshold"]
        single = birth_ready(
            group, dict(settings, contact_birth_support=1), independent
        )
        output = dict(
            members=sorted(r["id"] for r in group),
            baseline=False,
            one_clean=single,
            independent=len(voters),
            threshold=floor,
            margin=self.margin,
            face_floor=self.face_floor,
            dual=False,
            face_one=False,
            face_two=False,
            geometry_one=False,
            geometry_two=False,
            pairs=[],
        )
        if len(voters) < max(2, settings["min_support"]):
            return dict(output, reason="insufficient_support")
        if len({frame(r) for r in group}) != len(group):
            return dict(output, reason="copresent")
        if len({r.get("face_person") for r in group if r.get("face_person")}) > 1:
            return dict(output, reason="different_owners")
        for r in group:
            q = quality(r)
            proof = q.get("contact_face_evidence")
            if (
                q.get("query_only")
                or (proof and ownership_conflict(proof))
                or not body_gate(r, settings)["eligible"]
            ):
                return dict(output, reason="anchor_or_ownership")
        views = {r["id"]: self.source(r) for r in candidates}
        if not all(r["id"] in views for r in voters):
            return dict(output, reason="incomplete_frame")
        pairs = output["pairs"]
        for a, b in combinations(voters, 2):
            pairs.append(self.pair(a, b, candidates, views, floor))
        if not all(p["passes"] for p in pairs):
            return dict(output, reason="pair_veto")
        output.update(dual=True, reason=None)
        for key, n in [("one", 1), ("two", 2)]:
            output["geometry_" + key] = all(p["votes"] >= n for p in pairs)
            output["face_" + key] = all(p["quality_votes"] >= n for p in pairs)
        return output


_current = ContextVar("contact_corroboration", default=None)


@contextmanager
def capture(source, model, **options):
    audit = Audit(source, model, **options)
    token = _current.set(audit)
    try:
        yield audit
    finally:
        _current.reset(token)
        audit.cache.clear()


def observe(group, rows, settings, independent, birth_ready):
    audit = _current.get()
    if audit is not None:
        audit.records.append(
            audit.evaluate(group, rows, settings, independent, birth_ready)
        )


def active():
    return _current.get() is not None
