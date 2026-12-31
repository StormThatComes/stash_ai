"""Use the original, pre-alias face core for local body comparisons only."""
from collections import defaultdict
import json


def witnesses(db, scan, config):
    """Only direct, current, local aliases with a complete original face proof."""
    from .reference_roles import latest_candidate_rowid, observation_sql, STRICT_REASONS
    from .person_signal import contract
    from .clustering import matching_policy

    links = defaultdict(lambda: defaultdict(set))
    for source, target, face, prior, candidate_policy in db.execute(f"""
        SELECT json_extract(c.payload,'$.merged_from'), c.person, m.observation,
               json_extract(c.payload,'$.prior_reason'),c.policy
        FROM candidates c JOIN members m ON m.observation={observation_sql('c')}
        WHERE c.scan=? AND c.status='accepted' AND m.person=c.person AND json_valid(c.payload)
        AND json_extract(c.payload,'$.reason')='hybrid_identity'
        AND c.rowid={latest_candidate_rowid('m.observation')}
        AND json_extract(c.payload,'$.hybrid_merge.source')=json_extract(c.payload,'$.merged_from')
        AND json_extract(c.payload,'$.hybrid_merge.target')=c.person""",(scan,)):
        if prior in STRICT_REASONS:
            links[target][source].add((face,candidate_policy))
    if not links:
        return {}
    policy, expected = matching_policy(config), contract(config)
    limit = config.data['sapiensid']['execution']['plan_bytes']
    result = {}
    for target, sources in links.items():
        if len(sources)!=1:
            continue
        (source, faces), = sources.items()
        faces={oid for oid, candidate_policy in faces if candidate_policy==policy}
        if not faces:
            continue
        row = db.execute("SELECT evidence FROM identity_merges WHERE source=? AND target=? "
                         "AND status='local' AND length(evidence)<=?", (source,target,limit//8)).fetchone()
        if not row:
            continue
        proof = json.loads(row[0])
        if (proof.get('route')!='sapiensid_hybrid' or proof.get('outcome')!='merge'
                or proof.get('frozen') is not True or proof.get('blockers')!=[]
                or proof.get('policy')!=policy or proof.get('contract')!=expected
                or set(proof.get('original_cores',()))!={source,target}):
            continue
        for pair in proof.get('proofs',()):
            people = [pair.get('left'),pair.get('right')]
            if (set(people)!={source,target} or pair.get('blockers')!=[]
                    or pair.get('cooccurring') is not False or len(pair.get('observations',()))!=2):
                continue
            for oid in faces.intersection(pair['observations'][people.index(source)]):
                result[oid]=target
    return result


def extend(rows, decisions, frozen):
    """Scene lookups cannot add face or global body witnesses, even on a later pass."""
    from .body_identity import anchor, independent
    settings = frozen.settings
    by_owner = defaultdict(list)
    for row in rows:
        owner = row.get('_hybrid_local')
        if not owner or owner in frozen.seeds or row.get('_contact_correction'):
            continue
        d = decisions.get(row['id'],{})
        if (d.get('reason')=='measured_face_association' and d.get('person')==owner
                and row.get('face_quality_ok') and anchor(row,settings)):
            by_owner[owner].append(row)
    additions={}
    for owner, bank in by_owner.items():
        if len({r['cue'] for r in bank})!=len(bank):
            continue
        unique = independent(bank,settings)
        if len(unique) < max(3,settings['attach_min_support'],settings['min_support']):
            continue
        additions[owner]=unique
        for row in unique:
            decisions[row['id']].update(reference_scope='scene',scene_anchor_check='original_hybrid_core')
    if additions:
        frozen.add_scene_anchors(additions, minimum=3)
