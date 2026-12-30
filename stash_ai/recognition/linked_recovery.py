"""Corroborate a scene body core with repeated, unassigned face queries."""
import json
import math

from .independent_evidence import count
from .reference_roles import latest_candidate_rowid


def supported(settings, *, votes, comparisons, violations, weakest, body_mean, body_minimum, support):
    """Only a small tail of detector links may disagree. Never trim a strict face."""
    body = settings['sapiensid']
    match = body['matching']['person_threshold']
    margin = settings['recognition']['ambiguity_margin']
    return (votes >= max(3, settings['recognition']['min_merge_support'])
            and support >= max(4, body['identities']['attach_min_support'])
            and body_mean >= max(.20, match) and body_minimum >= match
            and comparisons > 0 and 0 < 20 * violations <= comparisons
            and weakest >= -min(.02, margin))


def _nominations(db, links, source, target, config):
    from .clustering import matching_policy
    from .database import encoded
    from .scan_heads import predicate
    policy = matching_policy(config)
    settings = config.data['recognition']
    votes = []
    for link in links:
        row = db.execute(f"""
            SELECT o.scan,o.cue,o.seconds,o.quality,c.payload FROM observations o
            JOIN candidates c ON c.rowid={latest_candidate_rowid('o.id')} AND c.scan=o.scan
            JOIN body_observations b ON b.face=o.id AND b.scan=o.scan AND b.cue=o.cue
            JOIN body_members bm ON b.id=bm.observation
            WHERE o.id=? AND b.id=? AND c.policy=? AND c.status='withheld' AND c.person IS NULL
            AND o.rejected IS NULL AND bm.person=? AND bm.status='accepted'
            AND json_extract(bm.proof,'$.reason') IN ('body_scene_core','body_core_attachment')
            AND NOT EXISTS (SELECT 1 FROM members WHERE observation=o.id)
            """, (link['id'], link['body_links'][0], policy, source)).fetchone()
        if row is None:
            return 0
        payload = json.loads(row['payload'])
        if payload.get('reason') != 'final_recovery_insufficient_support':
            continue
        proof = payload.get('final_recovery') or {}
        # Resolve the original medoids on current membership. Cold replay
        # labels can differ from their durable labels after binding.
        refs = proof.get('medoids') or proof.get('scoring_references')
        if not refs or not proof.get('frozen'):
            continue
        owners = list(db.execute('SELECT m.person FROM observations o JOIN members m ON m.observation=o.id '
            'JOIN scans s ON s.id=o.scan WHERE o.id IN (SELECT value FROM json_each(?)) '
            'AND o.rejected IS NULL AND ' + predicate(), (encoded(refs),)))
        if len(owners) != len(set(refs)) or any(r[0] != target for r in owners):
            return 0
        if proof.get('minimum', -1) >= settings['match_threshold'] + settings['ambiguity_margin']:
            votes.append(row)
    if len({v['scan'] for v in votes}) != 1:
        return 0
    return min(count(votes), len({v['cue'] for v in votes}))


def adjudicate(pair, bank, config, evidence):
    """Keep normal component, co-presence, outsider and publication checks."""
    if (pair['blockers'] != ['face_contradiction'] or not pair.get('support')
            or min(pair['support']) < 4 or pair['score'] < .20 or pair.get('minimum_is_upper_bound')
            or pair['minimum'] < config.data['sapiensid']['matching']['person_threshold']):
        return
    a, b = pair['people']
    if any(bank[p].get('provisional') or bank[p].get('foreground_query') for p in (a,b)):
        return
    faces = [bank[p]['faces'] for p in (a,b)]
    if not all(3 <= len(side) <= 512 for side in faces):
        return
    if any(r.get('inherited') for side in faces for r in side):
        return
    only_links = [all(len(r.get('body_links', ())) == 1 for r in side) for side in faces]
    if sum(only_links) != 1:
        return
    index = only_links.index(True)
    source, target = pair['people'][index], pair['people'][1-index]
    links, refs = faces[index], faces[1-index]
    if (len(links) > 32 or sum(not r.get('body_links') for r in refs) < 3
            or evidence.db.execute('SELECT 1 FROM members WHERE person=? LIMIT 1', (source,)).fetchone()):
        return
    votes = _nominations(evidence.db, links, source, target, config)
    comparisons = len(links) * len(refs)
    if votes < 3 or comparisons + sum(evidence.stats[k] for k in (
            'body_witness_comparisons','face_witness_comparisons')) > evidence.limit:
        return
    from .inspection_runtime import check_cancelled
    floor = config.data['sapiensid']['matching']['face_floor']
    evidence.charge(comparisons, 'face')
    weakest, violations = 1., 0
    for link in links:
        check_cancelled()
        vector = evidence.feature(link, 'face')
        for ref in refs:
            score = float(vector @ evidence.feature(ref, 'face'))
            if not math.isfinite(score):
                return
            weakest = min(weakest, score)
            violations += int(score < floor)
    if supported(config.data, votes=votes, comparisons=comparisons, violations=violations,
                 weakest=weakest, body_mean=pair['score'], body_minimum=pair['minimum'], support=min(pair['support'])):
        pair['link_review'] = dict(origin='unassigned_scene_links', independent_matches=votes,
                                   comparisons=comparisons, violations=violations, minimum=weakest, confirmed=True)
        pair['face_evidence'] = 'corroborated_scene_links'
        pair['blockers'].remove('face_contradiction')
