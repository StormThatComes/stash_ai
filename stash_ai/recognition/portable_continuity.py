"""Transfer only one cut certificate per cue, including cues without detections."""


def valid(bits, total):
    return (isinstance(bits, str) and len(bits) == total and bits.startswith('0')
            and not set(bits).difference('01'))


def export(db, scan, header):
    row = db.execute('SELECT value FROM metadata WHERE key=?', ('cue-continuity:'+scan,)).fetchone()
    if row and valid(row[0], header['total']):
        header['continuity'] = row[0]


def restore(db, scan, header, votes):
    total = header['total']
    if 'continuity' in header:
        bits = header['continuity']
        if not valid(bits, total):
            raise ValueError('Invalid Replay continuity map.')
    else:
        # Older archives contain the same decision on individual observations.
        # Do not allocate based on an untrusted, possibly sparse frame count.
        end = max(votes, default=0)
        if not (0 < end < total and end <= 1_000_000):
            return
        bits = '0' + ''.join('1' if votes.get(cue) else '0' for cue in range(1, end+1))
    db.execute('INSERT INTO metadata VALUES (?,?)', ('cue-continuity:'+scan, bits))


def record(votes, cue, quality):
    ok = quality.get('transition_verified') is True and not quality.get('source_gap')
    votes[cue] = votes.get(cue, True) and ok
