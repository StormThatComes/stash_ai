"""Paired contact diagnostics on one fixed reference bank, including non-audit rebuilds."""
from collections import Counter, defaultdict
import json
from types import SimpleNamespace

import numpy as np

from .body_numeric import domain, domain_adjusted_score, pixel


def opposite_contract(config):
    from .body_observations import contract
    from .config import plain
    data = plain(config.data)
    refinement = data['sapiensid']['pose']['refinement']
    refinement['masked_identity_crop'] = not refinement.get('masked_identity_crop', False)
    return contract(SimpleNamespace(data=data))


def _address(geometry, quality):
    digest = quality.get('source_pixel_digest') or quality.get('pixel_digest')
    if digest and geometry.get('bounds') and geometry.get('keypoints'):
        return digest, tuple(geometry['bounds']), tuple(map(tuple, geometry['keypoints']))


def supply(db, rows, config, room):
    """Read a previously collected mask toggle only for exact, unique crop matches."""
    from .body_identity import quality, vector
    cues = set()
    for row in rows:
        if not row.get('face_person') or ('contact_face_evidence' in row['quality']
                and 'contact_link_source' not in row['quality']):
            continue
        q = quality(row)
        if q.get('detected_people',1)>1 and (q.get('contact_link_source') or not q.get('contact_face_evidence')):
            cues.add(row['cue'])
    if not cues or room < 16384:
        return
    pending = defaultdict(list)
    room = min(room, 16 << 20)
    for row in rows:
        if row['cue'] in cues and row.get('_owner_probe') is None and domain(row) in ('full','masked'):
            pending[row['scan'],row['cue']].append(row)
    if not pending:
        return
    alternate = opposite_contract(config)
    for (scan,cue), items in pending.items():
        addresses = [_address(json.loads(row['geometry']),quality(row)) for row in items]
        counts = Counter(addresses)
        seen = {}
        for payload, geometry, blob in db.execute(
                'SELECT quality,geometry,embedding FROM body_observations '
                'WHERE scan=? AND cue=? AND contract=? AND rejected IS NULL AND embedding IS NOT NULL',
                (scan,cue,alternate)):
            q = json.loads(payload).get('quality',{})
            address = _address(json.loads(geometry),q)
            if address and counts[address]==1:
                seen[address] = None if address in seen else (q.get('embedding_foreground'),blob)
        for row, address in zip(items, addresses):
            match = seen.get(address)
            if not match or {domain(row),match[0]} != {'full','masked'}:
                continue
            try:
                value = vector(dict(embedding=match[1]))
            except ValueError:
                continue
            if room < value.nbytes:
                return
            room -= value.nbytes
            row['_contact_input'] = value.tobytes()


def compare(first, second, modes, penalty):
    """Never promote the more favourable view or use diagnostic scores as witnesses."""
    def views(row):
        other = row.get('_owner_probe') or row.get('_contact_input')
        name = domain(row)
        if name not in ('full','masked') or other is None:
            return {}
        return {name:row['_vector'], 'masked' if name=='full' else 'full':np.frombuffer(other,'<f4')}

    left, right = views(first), views(second)
    if not left or not right:
        return dict(status='alternate_unavailable')
    result = {}
    for name in ('full','masked'):
        pairs = []
        for mode in modes:
            refs = {}
            for r in mode:
                refs.setdefault(pixel(r) or r['id'],r)
            if refs:
                pairs.append(tuple(sum(domain_adjusted_score(float(v @ r['_vector']),name,domain(r),penalty)
                                       for r in refs.values())/len(refs) for v in (left[name],right[name])))
        if not pairs:
            return dict(status='no_references')
        result[name] = dict(linked=max(p[0] for p in pairs), inferred=max(p[1] for p in pairs))
    return dict(status='measured',**result)
