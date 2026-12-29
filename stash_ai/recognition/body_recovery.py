"""Query-only recovery after independent scene cores obtain global support."""
from .body_attempts import transition
from .resource_errors import ResourceLimit
import json
from .database import encoded
from .face_landmark_fallback import body_face_sql


def recover(database,selected,config):
    from .body_identity import Scores,anchor,vector,policy
    from .body_observations import contract
    from .body_guards import FaceGuard,resolve_claims
    from .clustering import vector as face_vector
    db=database.connection;settings=config.data['sapiensid']['identities']
    reasons={'body_anchor_quality','body_anchor_pixels','body_anchor_pixels_missing',
             'body_anchor_keypoint_rules', 'body_anchor_keypoint_rules_missing', 'fragment_auxiliary_retry'}
    from .identity_merges import canonical
    from .body_retry import locked, retryable, commit, supplement
    retry_reasons={'anonymous_body_track','body_copresence_conflict'}
    ambiguous={'body_group_competing_identity','ambiguous_or_insufficient_face_body_bank'}
    from .body_reads import metrics, stream, recoverable
    columns = ','.join('b.'+r[1] for r in db.execute('PRAGMA table_info(body_observations)') if r[1] not in ('embedding','crop'))
    from .frame_controls import BodyTiles
    tiles = BodyTiles(db)
    for item in recoverable(db,selected,reasons|ambiguous|retry_reasons):
        rows=[];decisions={};cost=0
        stats = metrics(item['scan'],'recovery_inputs')
        for raw in stream(db,stats,'SELECT '+body_face_sql(settings=config.data['sapiensid']['identities'])+','+columns+',m.person,m.status,m.role,m.proof,o.dimensions AS face_dimensions,'
                'o.quality AS face_quality,o.embedding AS face_embedding,o.rejected AS face_rejected FROM body_observations b '
                'JOIN body_members m ON m.observation=b.id LEFT JOIN observations o ON o.id=b.face '
                'WHERE b.scan=? AND b.contract=? AND b.rejected IS NULL AND b.embedding IS NOT NULL AND m.policy=?',
                (item['scan'],contract(config),policy(config))):
            row=tiles.mark(dict(raw));cost+=len(row['quality'])+len(row['proof'])+len(row['anchor_face'] or '')+4096
            if cost>config.data['sapiensid']['execution']['reference_bytes']:
                raise ResourceLimit('Person recovery references exceed sapiensid.execution.reference_bytes.')
            row['_face_vector']=(face_vector(dict(dimensions=row['face_dimensions'],embedding=row['face_embedding']))
                if row['face_embedding'] is not None and row['face_rejected'] is None else None)
            decisions[row['id']]=dict(json.loads(row['proof']),person=row['person'],status=row['status'],role=row['role'])
            rows.append(row)
        # Original scene anchors remain frozen, including those downgraded by
        # a global alias. Recovered queries can never enter these banks.
        banks={};confirmed=set();queries=[]
        by_id={r['id']:r for r in rows}
        occupied,certain=locked(rows,decisions)
        # Re-read canonical owners after global reconciliation. A maskless
        # rejected body can block a claim, but cannot unlock a rival as a
        # measured body would or provide a reference for a query-only retry.
        from .masked_face_claims import reservations
        for cue, owner, _ in reservations(db, item['scan'], contract(config)):
            occupied[cue].add(owner)
        from .confirmed_fragments import lost_veto, stable
        def competition_changed(proof):
            if lost_veto(proof, decisions):
                return True
            if proof['reason']=='body_group_competing_identity':
                peers=[by_id.get(k) for k in proof.get('competing_witnesses',())]
                if len(peers)!=2 or not all(peers):
                    return False
                return (peers[0]['status']=='accepted' and (peers[1]['person']==peers[0]['person']
                        or peers[1]['status']=='withheld'))
            owner,rival=proof.get('query_owner'),proof.get('rival')
            # Defer the real alias check until all confirmed scene banks are known.
            return bool(owner and rival and proof.get('failed_checks')==['margin'])
        for row in rows:
            proof=decisions[row['id']]
            if row['person'] is not None and not proof.get('view_exclusion') and anchor(row,settings) and (
                    row['role']=='anchor' or proof.get('reason')=='body_scene_core'):
                banks.setdefault(row['person'],[]).append(row)
                if row['status']=='accepted':confirmed.add(row['person'])
            elif retryable(row,proof,certain):
                queries.append(row)
            elif row['status']=='withheld' and (proof.get('retry_when')=='confirmed_core_changes' or
                    proof.get('reason') in reasons and not anchor(row,settings) or
                    proof.get('reason') in ambiguous and competition_changed(proof)):
                queries.append(row)
        from .merged_rivals import resolved, original_anchor, margin_attempt
        from .merged_rivals import view_bindings, view_anchor
        wanted = {p for q in queries if (attempt := margin_attempt(decisions[q['id']]))
                  for p in (attempt.get('query_owner'),attempt.get('rival')) if p}
        bindings = view_bindings(db, confirmed, wanted-confirmed)
        from functools import lru_cache

        @lru_cache(maxsize=256)
        def root(person):
            if person in bindings:
                return bindings[person]
            owner = canonical(db, person)
            # Do not unlock a tie through an unconfirmed external redirect.
            while person != owner:
                target, status = db.execute('SELECT target,status FROM identity_merges WHERE source=?',
                                            (person,)).fetchone()
                if status == 'pending':
                    return None
                person = target
            return owner

        # A weak rival remains a veto until an actual merge joins both owners.
        ties, sources, recovered = {}, set(), {}
        for query in queries:
            proof = margin_attempt(decisions[query['id']])
            if proof:
                owner = resolved(proof, root)
                if owner is not None:
                    ties[query['id']] = owner
                    sources.update((proof['query_owner'], proof['rival']))
        if ties:
            for row in rows:
                if (row['person'] in confirmed and row['role']=='auxiliary' and
                        (original_anchor(row, json.loads(row['proof']), sources, root) or
                         view_anchor(db,row,json.loads(row['proof']),sources,bindings)) and anchor(row,settings)):
                    recovered.setdefault(row['person'], []).append(row)
        queries = [q for q in queries if q['id'] in ties or not margin_attempt(decisions[q['id']])]
        if queries:
            from itertools import chain,islice
            needed = iter(chain(queries, *banks.values(), *recovered.values()))
            while batch := {row['id']:row for row in islice(needed,256)}:
                cost += len(batch)*4096*4*3
                if cost > config.data['sapiensid']['execution']['reference_bytes']:
                    raise ResourceLimit('Person recovery references exceed sapiensid.execution.reference_bytes.')
                stats = metrics(item['scan'],'recovery_vectors')
                for raw in stream(db,stats,'SELECT id,embedding FROM body_observations WHERE id IN (SELECT value FROM json_each(?))',
                                  (encoded(list(batch)),),batch=16):
                    batch[raw['id']]['_vector'] = vector(raw,stats=stats)
        scores=Scores(config);guard=FaceGuard(db,config,scores=scores)
        from .body_seed_modes import FrozenSeeds
        modes = FrozenSeeds(banks,scores,settings) if queries else None
        joined_modes = modes
        if recovered:
            joined_modes = FrozenSeeds({owner: [*bank, *recovered.get(owner, ())]
                                        for owner, bank in banks.items()},scores,settings)
        proposed = {}
        for row in queries:
            prior = decisions[row['id']]
            if prior.get('separated_torso'):
                # Same frozen cores as the rejected local claim.
                continue
            blocker = prior.get('track_blocker', {}).get('reason')
            if blocker in ('different_face_root','unresolved_partner','competing_transition'):
                continue
            rooted_owner = prior.get('open_face_root', {}).get('owner')
            target = ties.get(row['id'])
            if margin_attempt(prior) and target is None:
                continue
            current = joined_modes if target is not None else modes
            ranking = current.rank(row,guard)
            if prior['reason']=='body_copresence_conflict':
                # Exclude only the owner locked by a measured face in this cue.
                ranking = [entry for entry in ranking if entry[2] not in certain[row['cue']]]
            if (target is not None or prior['reason']=='anonymous_body_track' or 'support' in prior.get('failed_checks',())
                    or prior.get('anonymous_fragment')):
                ranking = supplement(row, ranking, current, confirmed, decisions)
            allowed = [item for item in ranking if item[4] and item[2] in confirmed]
            if not allowed:
                continue
            mean,minimum,person,witnesses,*_ = allowed[0]
            if target is not None and person != target:
                continue
            if person in occupied[row['cue']]:
                continue
            from .body_identity import independent
            refs = independent(witnesses, settings)
            if (len(refs)<settings['attach_min_support'] or
                    len(independent([*refs,row],settings))<=len(refs)):
                continue
            if (prior['reason']=='ambiguous_or_insufficient_face_body_bank' and
                    'support' in prior.get('failed_checks',()) and
                    len(refs)<=prior.get('independent_support',0)):
                continue
            runner,rival = max(((item[5],item[2]) for item in ranking if item[2]!=person), default=(-1., None))
            if prior['reason']=='ambiguous_or_insufficient_face_body_bank':
                from .episode_claims import improved
                if not improved(prior,mean,minimum,len(refs),runner):
                    continue
            recovering = lost_veto(prior, decisions)
            if recovering and (root(prior['query_owner']) != person or not stable(
                    row, witnesses, scores, settings, decisions, runner)):
                continue
            if (rooted_owner in (None,person) and person in confirmed and mean>=settings['match_threshold'] and minimum>=settings['cohesion_threshold']
                    and mean-runner>=settings['ambiguity_margin']):
                proposed[row['id']] = dict(person=person,status='accepted',role='auxiliary',
                    independent_support=len(refs),required_support=settings['attach_min_support'],
                    reason='body_confirmed_core_attachment',score=mean,minimum=minimum,runner=runner,rival=rival,
                    threshold=settings['match_threshold'],cohesion_threshold=settings['cohesion_threshold'],
                    required_margin=settings['ambiguity_margin'],reference_count=len(witnesses),
                    witness_ids=[w['id'] for w in witnesses[:8]])
                if recovering:
                    proposed[row['id']].update(claim_review='retired_minimum_rechecked', reference_scope='none')
                if target is not None:
                    proposed[row['id']]['resolved_bank_rival'] = True
        commit(rows, decisions, proposed, settings, scores)
        before = {r['id']:(r['person'],r['status']) for r in rows}
        resolve_claims(rows,decisions,config,scores=scores)
        for row in rows:
            proof=decisions[row['id']]
            if before[row['id']]==(proof['person'],proof['status']):
                continue
            db.execute('UPDATE body_members SET person=?,status=?,role=?,proof=? WHERE observation=?',
                (proof['person'],proof['status'],proof['role'],encoded(proof),row['id']))
