"""Like-for-like rankings of disputed and high-support VTT body claims."""
import json
import numpy as np

from .body_numeric import domain, pixel


def _eligible(row):
    if domain(row) not in ('full','masked'):
        return False
    pose = row.get('geometry') or {}
    if isinstance(pose, str):
        pose = json.loads(pose)
    if not isinstance(pose,dict):
        return False
    mask = pose.get('pose_refinement') or {}
    correction = mask.get('rf_negative') or {}
    if (mask.get('mask_conflict') or mask.get('foreign_prompt_hits') or
            mask.get('reason') in ('foreign_core_in_mask','negative_prompt_in_mask') or
            correction.get('retained_joints',0) < correction.get('supported_joints',0)):
        return False
    return True


def _pair(row):
    alternate = row.get('_paired_input') or row.get('_owner_probe')
    if not alternate or not _eligible(row):
        return
    vectors = row['_vector'], np.frombuffer(alternate, '<f4')
    return vectors if domain(row)=='full' else vectors[::-1]


def rank(query, bank, prepared, *, mode_cache=None):
    pair = _pair(query)
    if not pair:
        return dict(status='query_unavailable')
    from .body_identity import independent
    from .paired_consumers import compared
    ranks = [{}, {}]
    peaks = [{}, {}]
    backfill = []
    examined = 0
    query_digest = pixel(query)
    settings = {'min_appearance_distance': 0, **bank.settings}
    required = max(2,bank.settings.get('attach_min_support',2))
    incomplete = False
    coverage = dict(owners_total=len(bank.modes), modes_total=0, excluded_modes=0,
                    complete_modes=0, incomplete_modes=0, owners_without_votes=0)
    missing = dict(no_alternate=0,invalid_input=0,same_cue=0,repeated_crop=0,
                   dependent=0,short_modes=0,missing_votes=0)
    for owner, modes in bank.modes.items():
        for mode in modes:
            coverage['modes_total'] += 1
            if not mode and getattr(bank, 'held_out', None) and id(mode) in bank.held_out:
                coverage['excluded_modes'] += 1
            # Remove the same cue and duplicate crops in both domains together.
            candidates, absent = [], []
            examined += len(mode)
            for row in mode:
                oid = row['id']
                if oid not in prepared:
                    vectors = _pair(row)
                    absent_input = not (row.get('_paired_input') or row.get('_owner_probe'))
                    fillable = absent_input and _eligible(row)
                    prepared[oid] = (vectors, pixel(row) or oid, fillable)
                vectors, digest, fillable = prepared[oid]
                if not vectors:
                    reason = 'no_alternate' if fillable else 'invalid_input'
                    missing[reason] += 1
                    if reason=='no_alternate' and row['cue']!=query['cue'] and digest!=query_digest:
                        absent.append(row)
                elif row['cue']==query['cue']:
                    missing['same_cue'] += 1
                elif digest==query_digest:
                    missing['repeated_crop'] += 1
                else:
                    candidates.append(row)
            # Only reuse an unchanged set. Even one excluded cue or repeated
            # crop can change the independent matching of all other witnesses.
            reusable = mode_cache is not None and len(candidates) == len(mode)
            cached = mode_cache.get(id(mode)) if reusable else None
            if cached is None:
                ids = tuple(r['id'] for r in independent(candidates, settings))
                refs = [prepared[oid][0] for oid in ids]
                if reusable:
                    mode_cache[id(mode)] = ids,refs
            else:
                ids,refs = cached
            missing['dependent'] += len(candidates)-len(refs)
            if len(refs)<required:
                coverage['incomplete_modes'] += 1
                missing['short_modes'] += 1
                missing['missing_votes'] += required-len(refs)
                incomplete = True
                # A single missing input can complete this exact mode. A hint is not a vote.
                if (len(refs)+1==required and len(absent)==1 and len(backfill)<4 and
                        len(independent(candidates+absent,settings))>=required):
                    backfill.append(absent[0]['id'])
                continue
            coverage['complete_modes'] += 1
            from .paired_consumers import reserve
            if not reserve(2*len(refs)):
                return dict(status='comparison_budget', complete=False)
            compared(query,ids)
            for i, vector in enumerate(pair):
                scores = [float(vector @ ref[i]) for ref in refs]
                result = (sum(scores)/len(refs), min(scores), len(refs))
                if owner not in ranks[i] or result>ranks[i][owner]:
                    ranks[i][owner] = result
                    peaks[i][owner] = max(scores)
    missing['examined'] = examined
    missing['independent'] = examined-sum(missing[k] for k in (
        'no_alternate','invalid_input','same_cue','repeated_crop','dependent'))
    coverage['owners_without_votes'] = len(bank.modes) - len(ranks[0])
    if coverage['owners_without_votes']:
        incomplete = True
    if not ranks[0]:
        return dict(status='no_paired_support', coverage=coverage, deficiencies=missing,missing_references=backfill)
    result = dict(owners=len(ranks[0]), complete=not incomplete, coverage=coverage)
    if incomplete:
        result['deficiencies'] = missing
        result['missing_references'] = backfill
    for side, scores, high in zip(('full','masked'),ranks,peaks):
        ordered = sorted(scores, key=lambda p:(-scores[p][0],p))
        winner = ordered[0]
        mean, low, count = scores[winner]
        result[side] = dict(owner=winner,score=mean,minimum=low,maximum=high[winner],support=count,
                            margin=mean-scores[ordered[1]][0] if len(ordered)>1 else None)
    result['status'] = ('incomplete' if incomplete else 'unopposed' if len(ranks[0])<2
                        else 'same' if result['full']['owner']==result['masked']['owner'] else 'changed')
    return result


def disputed(rows, decisions, frozen):
    from .body_identity import quality
    if not frozen or not frozen.modes:
        return
    prepared, mode_cache = {}, {}
    floor = max(4, frozen.settings.get('attach_min_support', 2))
    for row in rows:
        d = decisions[row['id']]
        if d.get('role') != 'auxiliary':
            continue
        high = (d.get('reason') == 'frozen_face_body_bank' and d.get('status') == 'accepted'
                and d.get('person') is not None
                and d.get('independent_support', 0) >= max(floor, d.get('required_support', 0)))
        if not (row.get('_paired_input') or row.get('_owner_probe')):
            if high and d.get('owner_probe'):
                d['paired_banks'] = dict(status='query_unavailable', high_support=True)
            continue
        if high:
            proof = rank(row, frozen, prepared, mode_cache=mode_cache)
            proof['high_support'] = True
            for side in ('full', 'masked'):
                if side in proof:
                    proof[side]['matches_claim'] = proof[side]['owner'] == d['person']
            d['paired_banks'] = proof
            continue
        if len(frozen.modes) < 2:
            continue
        q = quality(row)
        if ((q.get('box_overlap') or 0)>=.50 or q.get('merged_pose_risk') or
                (d.get('track_blocker') or {}).get('reason')=='unresolved_partner' or
                (q.get('foreground_probe') or {}).get('status') in ('inconsistent','rival') or
                (d.get('owner_probe') or {}).get('status')=='changed'):
            d['paired_banks'] = rank(row, frozen, prepared, mode_cache=mode_cache)


def export(proof):
    from .fragmentation_records import code, numbers, person
    result = dict(status=code(proof['status']), **numbers(proof,('owners','complete','high_support')))
    if proof.get('coverage'):
        result['coverage'] = numbers(proof['coverage'], ('owners_total','modes_total','excluded_modes',
            'complete_modes','incomplete_modes','owners_without_votes'))
    if proof.get('missing_references'):
        from .fragmentation_records import obs
        result['missing_references'] = [obs(i) for i in proof['missing_references'][:4]]
    if isinstance(proof.get('deficiencies'), dict):
        result['deficiencies'] = numbers(proof['deficiencies'], ('no_alternate','invalid_input',
            'same_cue','repeated_crop','dependent','short_modes','missing_votes','examined','independent'))
    for name in ('full','masked'):
        if name in proof:
            item = proof[name]
            result[name] = dict(owner=person(item['owner']),
                                **numbers(item,('score','minimum','maximum','support','margin','matches_claim')))
    return result
