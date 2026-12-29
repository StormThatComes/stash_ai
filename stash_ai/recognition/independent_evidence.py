"""One cue/time slot or repeated retained crop is one independent witness.

Only an explicit pixel fingerprint is deduplicated. Equal embeddings alone do
not imply equal pixels. Typed body evidence uses cues; legacy face evidence
retains its timestamp-based semantics.
"""
from .run_cache import metadata


def stamp(row):
    if 'evidence_kind' in row.keys() and row['evidence_kind']=='person' and 'cue' in row.keys():
        if '_source_tile' in row.keys():
            return 'tile', row['_source_tile']
        return row['scan'],('cue',row['cue'])
    return row['scan'],row['seconds']


def unit(row):
    if 'evidence_kind' in row.keys() and row['evidence_kind']=='person':
        # Body pixels have their own namespace. A face crop (or its alias)
        # neither confirms nor deduplicates the person encoder's input.
        try:
            projection='person_metadata' in row.keys()
            raw=row['person_metadata'] if projection else row['quality'] if 'quality' in row.keys() else '{}'
            record=metadata(raw) if isinstance(raw,str) else raw
            value=record.get('quality',{}).get('pixel_digest')
            # Solver goals historically flattened a *typed body* fingerprint.
            # Projection rows must never fall back to their face's quality.
            if not projection and not value:value=record.get('evidence_pixel_sha256')
            if isinstance(value,str) and value:return 'person_pixels',value
        except (ValueError,TypeError,AttributeError):pass
        return ('person',*stamp(row))
    if 'quality' in row.keys():
        try:
            record = metadata(row['quality'])
            value = record.get('evidence_independence_unit')
            if isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value):
                return row['scan'],'independent_pixels',value
            value = record.get('evidence_pixel_sha256')
            if isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value):
                from .evidence_pixels import canonical_pixel
                return 'pixels', canonical_pixel(value)
            value = record.get('evidence_crop_sha256')
            if isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value):
                return row['scan'], 'pixels', value
        except (ValueError, TypeError, AttributeError):
            pass
    return row['scan'], 'time', row['seconds']


def body_vote(row):
    """Project a body observation or a face-associated body onto physical votes."""
    result={k:row[k] for k in ('id','scan','cue','seconds','quality','person_metadata','_source_tile') if k in row.keys()}
    result['evidence_kind']='person'
    return result


class Votes:
    """Maximum independent timestamp/crop matching, independent of row order.

    A vote consumes both a timestamp and a retained pixel fingerprint. This
    avoids double counting simultaneous crops without collapsing a chain of
    otherwise independent timestamps. Legacy rows have timestamp-local pixels.
    """
    def __init__(self):
        self.edges = {}
        self.units = set()
        self._count = None
        self.owners = {}
        self.unmatched = set()

    def add(self, row):
        timestamp = stamp(row)
        fingerprint = unit(row)
        self.units.add(fingerprint)
        if timestamp not in self.edges:
            self.unmatched.add(timestamp)
        choices = self.edges.setdefault(timestamp, set())
        if fingerprint not in choices:
            choices.add(fingerprint)
            self._count = None

    def __contains__(self, value):
        return value in self.units

    def set_matching(self, owners):
        """Reuse the maximum matching used to select the actual proof rows."""
        self.owners = owners
        self.unmatched = self.edges.keys()-set(owners.values())
        self._count = len(owners)

    def update(self, other):
        self.units.update(other.units)
        for stamp, pixels in other.edges.items():
            if stamp not in self.edges:
                self.unmatched.add(stamp)
            self.edges.setdefault(stamp, set()).update(pixels)
        self._count = None

    def __len__(self):
        return self.match()

    def match(self, key=repr):
        if self._count is not None:
            return self._count
        owners = self.owners
        # Iterative augmenting paths avoid Python recursion on long clips.
        for start in sorted(self.unmatched, key=key):
            pending, parents, visited = [start], {}, {start}
            endpoint = None
            while pending and endpoint is None:
                stamp = pending.pop()
                for pixel in sorted(self.edges[stamp], key=key):
                    owner = owners.get(pixel)
                    if owner is None:
                        endpoint = stamp, pixel
                        break
                    if owner not in visited:
                        visited.add(owner)
                        parents[owner] = stamp, pixel
                        pending.append(owner)
            if endpoint is not None:
                self.unmatched.remove(start)
                stamp, pixel = endpoint
                owners[pixel] = stamp
                while stamp in parents:
                    previous, pixel = parents[stamp]
                    owners[pixel] = previous
                    stamp = previous
        self._count = len(owners)
        return self._count


def count(rows):
    votes = Votes()
    for row in rows:
        votes.add(row)
    return len(votes)


def representatives(rows):
    """Return canonical proofs for a maximum independent matching."""
    rows = list(rows)
    votes = Votes()
    for row in rows:
        votes.add(row)
    len(votes)
    chosen = {}
    for row in rows:
        pixel = unit(row)
        if votes.owners.get(pixel) == stamp(row):
            chosen.setdefault(pixel, row)
    return list(chosen.values())


def grouped_counts(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(row[key], Votes()).add(row)
    return {name: len(votes) for name, votes in groups.items()}
