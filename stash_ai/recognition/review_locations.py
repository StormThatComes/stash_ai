"""Match unique observations across report generations without assuming stable IDs."""
from collections import Counter


def location(row):
    control = row.get('control') or {}
    if row['kind']=='body' and control.get('frame') and control.get('detector'):
        # Flat tuple survives JSON holdout manifest round trips.
        return (row['scene'],row['cue'],'body','vtt',control['frame'],*control['detector'])
    q = row.get('quality') or {}
    fields = ('pixels',) if row['kind']=='face' else ('width','height')
    values = (row.get('seconds'), *(q.get(k) for k in fields))
    if any(v is None for v in values):
        return None
    return (row['scene'],row['cue'],row['kind'],*values)


def measurement_change(a,b):
    if a is None:
        return 'both_missing' if b is None else 'gained'
    if b is None:
        return 'lost'
    return 'same' if a==b else 'changed'


def source_key(row):
    control = row.get('control') or {}
    if (row['kind']=='body' and control.get('source_frame') and control.get('detector')
            and row.get('seconds') is not None):
        return (row['scene'],row['seconds'],control['source_frame'],*control['detector'])


class Addresses:
    """Resolve exact locations first, then uniquely anchored source times."""
    def __init__(self):
        self.by_source = {}
        self.by_location = {}
        self.counts = Counter()

    def add(self,row,loc):
        key = source_key(row)
        if loc and key:
            self.by_source[key] = loc
            self.by_location[loc] = key
            self.counts[key] += 1

    def freeze(self,loc):
        key = self.by_location.get(loc)
        return (*loc,'source',*key) if key and self.counts[key]==1 else loc

    def resolve(self,loc,known):
        if loc and loc[2:4]==('body','vtt') and loc[9:10]==('source',):
            exact, source = loc[:9],loc[10:]
            if exact in known:
                return exact
            if self.counts[source]==1:
                return self.by_source[source]
        return loc
