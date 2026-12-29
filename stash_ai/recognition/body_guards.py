"""Face contradictions and simultaneous claims veto body-only evidence."""
from collections import defaultdict

from .body_attempts import transition



class FaceGuard:
    def __init__(self, db, config, *, scores=None, frozen=None):
        self.paired_torsos = {}
        self.frozen=frozen
        from .body_identity import Scores
        self.scores=scores if scores is not None else Scores(config)
        self.db = db
        self.floor = config.data['sapiensid']['matching']['face_floor']
        self.margin = config.data['sapiensid']['matching'].get('ambiguity_margin',0.)
        self.grouping = config.data.get('clustering', {})
        from collections import OrderedDict
        self.banks = OrderedDict()
        self.owner_versions = frozen is None and db is not None and db.execute("SELECT 1 FROM sqlite_master WHERE name='scene_owner_members'").fetchone()
        self.bank_bytes = 0
        self.bank_limit = min(8*1024**2, config.data['sapiensid']['execution']['reference_bytes']//16)

    def witnesses(self, person):
        from .body_scene_jobs import Witness, face_witness_query
        if self.frozen is not None:
            for raw in self.frozen.get(person,()):
                yield raw if isinstance(raw,Witness) else Witness(raw['dimensions'],raw['embedding'])
            return
        from .dependencies import version
        generation = version(self.db,'owner',person) if self.owner_versions else self.db.total_changes
        key = person, generation, self.db.execute('PRAGMA data_version').fetchone()[0]
        if key in self.banks:
            self.banks.move_to_end(key)
            yield from self.banks[key][0]
            return
        retained, used = [], 512
        for raw in self.db.execute(face_witness_query(), (person,)):
            value = Witness(*raw)
            used += 2*len(value.embedding)+len(value.quality)+512
            if used <= self.bank_limit:
                retained.append(value)
            else:
                retained.clear()
            yield value
        # Only a fully consumed bank is reusable; early vetoes store no prefix.
        if used <= self.bank_limit:
            while self.banks and self.bank_bytes+used > self.bank_limit:
                _, (_, amount) = self.banks.popitem(last=False)
                self.bank_bytes -= amount
            self.banks[key] = retained, used
            self.bank_bytes += used

    def allows(self, row, bank, person=None):
        if self.paired_torsos:
            key = row['id']
            for peer in bank:
                other = peer['id']
                if (key != other and (self.paired_torsos.get(key,other) != other
                                      or self.paired_torsos.get(other,key) != key)):
                    return False
        face = row.get('_face_vector')
        if face is None:
            return True
        import json
        from .pose_policy import anchor_visibility, anchor_pose_limit
        raw = row.get('face_quality')
        q = json.loads(raw) if isinstance(raw,str) else (raw or {})
        maximum = anchor_pose_limit(q, self.grouping)
        minimum = self.grouping.get('min_anchor_face_pixels')
        weak = ((maximum is not None and type(q.get('pose_deviation')) in (float, int)
                 and q['pose_deviation'] > maximum)
                or (minimum is not None and type(q.get('pixels')) in (float, int)
                    and q['pixels'] < minimum))
        from .sharpness_gates import failure, policy
        weak |= failure(q, policy(self.grouping, 'anchor_', 'min_anchor_sharpness')) is not None
        from .visibility import cached
        weak |= bool(cached(q) and q['visible_face_fraction']<anchor_visibility(self.grouping))
        others = (r for r in bank if r.get('_face_vector') is not None)
        if person is not None:
            # Stream complete face vetoes; a large owner must not allocate an
            # unbounded second reference bank outside the configured budget.
            others = self.witnesses(person)
        from .progress import tracking
        from stash_ai.runtime.cancellation import current
        token=current()
        first = None
        marginal = False
        first_support = None
        independent_times = independent_pixels = False
        distinct_time = distinct_pixels = False
        from .independent_evidence import unit
        with tracking(others,'Check body face vetoes',unit='face') as witnesses:
            for witness in witnesses:
                if token is not None:token.check()
                other = witness.validated if person is not None else witness['_face_vector']
                if len(face)!=len(other):
                    return False
                score = self.scores.face_similarity(face, other)
                strict = person is None or witness.strict
                if score >= self.floor:
                    if strict and score >= self.floor+self.margin and person is not None and not (independent_times and independent_pixels):
                        stamp = witness.scan,witness.seconds
                        pixel = unit(dict(scan=witness.scan,seconds=witness.seconds,quality=witness.quality))
                        if first_support is None:
                            first_support = stamp,pixel
                        independent_times |= stamp!=first_support[0]
                        independent_pixels |= pixel!=first_support[1]
                    continue
                if not weak and strict:
                    if (person is None or score < self.floor-self.margin
                            or (row.get('scan'),row.get('seconds'))==(witness.scan,witness.seconds)):
                        return False
                    marginal = True
                if person is None:
                    record = dict(scan=witness['scan'],seconds=witness['seconds'],quality=witness.get('face_quality') or '{}')
                else:
                    record = dict(scan=witness.scan,seconds=witness.seconds,quality=witness.quality)
                stamp = record['scan'],record['seconds']
                pixel = unit(record)
                if first is None:
                    first = stamp,pixel
                distinct_time |= stamp!=first[0]
                distinct_pixels |= pixel!=first[1]
                if distinct_time and distinct_pixels:
                    return False
        return not marginal or (independent_times and independent_pixels)


def resolve_claims(rows, decisions, config, *, scores=None):
    """Frozen measured face owners participate; only inferred claims change."""
    from .body_identity import Scores
    if scores is None:scores=Scores(config)
    claims = defaultdict(list)
    for row in rows:
        decision = decisions[row['id']]
        if decision['person'] is not None:
            claims[decision['person'], row['scan'], row['cue']].append(row)
    threshold = max(config.data['recognition']['match_threshold'],
                    config.data['recognition']['cooccurrence_merge_threshold'])
    lookup = None
    for group in claims.values():
        conflict = False
        for index, first in enumerate(group):
            for second in group[index + 1:]:
                a, b = first.get('_face_vector'), second.get('_face_vector')
                # A reflection needs measured face evidence. Similar clothes
                # alone cannot prove that two simultaneous bodies are one person.
                if a is None or b is None or len(a) != len(b) or scores.face_similarity(a,b) < threshold:
                    conflict = True
        if conflict:
            retained = None
            if len(group) == 2 and all(r.get('_face_vector') is None for r in group):
                from .body_seed_competition import permissive, shared_core
                settings = config.data.get('sapiensid', {}).get('identities', {})
                if permissive(settings):
                    if lookup is None:
                        # A witness disputed in its own cue must never decide another conflict.
                        lookup = {g[0]['id']: g[0] for g in claims.values() if len(g) == 1}
                    retained = shared_core(group, decisions, lookup, settings, scores)
            for row in group:
                decision = decisions[row['id']]
                if retained and row['id'] == retained[0]:
                    decision['claim_check'] = retained[1]
                    continue
                if decision['reason'] != 'measured_face_association':
                    transition(decision, person=None, status='withheld', reason='body_copresence_conflict')
                    if retained:
                        decision['claim_check'] = retained[1]
                    decision.pop('rooted_view', None)
                    decision.pop('rooted_track', None)
