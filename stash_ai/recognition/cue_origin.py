"""Adjacency in the original VTT survives sampling, queues and Pillow copies."""
from statistics import median


def origins(cues, selected):
    result = []
    for pos, index in enumerate(selected):
        gap = bool(pos and selected[pos-1]+1 != index)
        if pos and not gap:
            delta = cues[index].start - cues[index-1].start
            steps = [cues[j].start - cues[j-1].start
                     for j in range(max(1,index-4), min(len(cues),index+5)) if j != index]
            positive = [d for d in steps if d > 0]
            gap = delta <= 0 or bool(len(positive)>=2 and delta > 3*median(positive))
        result.append((index, cues[index].start, gap))
    return result


def stamp(source, index, image):
    if hasattr(source, 'origins'):
        image.info['_vtt_origin'] = source.origins[index]


def origin(image):
    return getattr(image, 'info', {}).get('_vtt_origin')


def record(image, quality):
    data = origin(image)
    if data:
        quality.update(source_cue=data[0], source_seconds=data[1], source_gap=data[2])


def consecutive(a, b, step=1):
    if b.get('source_gap'):
        return False
    if 'source_cue' in a or 'source_cue' in b:
        return ('source_cue' in a and 'source_cue' in b
                and b['source_cue']-a['source_cue']==step)
    return True


class CueSequence:
    """Check a full or sparse VTT traversal before committing its completion."""

    def __init__(self, indices):
        from stash_ai.runtime.cancellation import current
        self.token = current()
        self.indices = iter(indices)
        self.expected = next(self.indices, None)

    def check(self):
        if self.token is not None:
            self.token.check()

    def consume(self, index):
        self.check()
        if type(index) is not int or index != self.expected:
            raise ValueError(f'Unexpected VTT cue {index}, expected {self.expected}.')
        self.expected = next(self.indices, None)

    def finish(self):
        self.check()
        if self.expected is not None:
            raise ValueError(f'Missing VTT cue {self.expected} at end of input.')
