"""Cold per-film replay and paired open-set diagnostics on labelled retained input."""
from collections import Counter, defaultdict
from dataclasses import replace
from .config import plain

GRID = (.34, .38, .40, .42, .44, .46, .48, .50, .54)


def validate(samples, people, limit):
    """Samples map scene -> threshold name -> additive local metrics."""
    if type(limit) is not int or limit < 0:
        raise ValueError('The training false pair limit must be nonnegative.')
    histogram = Counter()
    held, baseline, folds = Counter(), Counter(), []
    names = tuple(next(iter(samples.values())))
    totals = {name:Counter() for name in names}
    scenes = defaultdict(set)
    for scene, values in samples.items():
        for person in people[scene]:
            scenes[person].add(scene)
        for name in names:
            totals[name].update(values[name])
    for scene, values in samples.items():
        excluded = {scene}
        for person in people[scene]:
            excluded.update(scenes[person])
        train = {}
        if len(excluded) < len(samples):
            for name in names:
                score = totals[name].copy()
                for other in excluded:
                    score.subtract(samples[other][name])
                if score['false_pairs'] <= limit and score['true_pairs'] > 0:
                    train[name] = (score['true_pairs'], -score['false_pairs'], score['assigned'], name == 'baseline')
        choice = max(train, key=train.get) if train else None
        fold = dict(scene=scene, training_scenes=len(samples)-len(excluded), chosen=choice,
                    purged_other_scenes=len(excluded)-1, held_out=None, baseline=values['baseline'])
        if choice is not None:
            histogram[choice] += 1
            fold['held_out'] = values[choice]
            held.update(values[choice])
            baseline.update(values['baseline'])
        folds.append(fold)
    delta = {k: held[k]-baseline[k] for k in held.keys() | baseline.keys()}
    return dict(training_false_pair_limit=limit, folds=folds, histogram=dict(histogram),
                no_recommendation=len(samples)-sum(histogram.values()), held_out=dict(held),
                baseline_same_folds=dict(baseline), delta=delta,
                search_only={k:dict(v) for k,v in totals.items()})


def paired(scores, owner, floor, margin):
    """Run the same open/closed query, recomputing both the winner and runner-up."""
    def decide(include):
        ranked = sorted(((s,k) for k,s in scores.items() if include or k != owner), reverse=True)
        if not ranked:
            return 'empty'
        best, key = ranked[0]
        if best < floor or (len(ranked) > 1 and
                (best == ranked[1][0] or best-ranked[1][0] < margin)):
            return 'abstain'
        return 'correct' if key == owner else 'wrong'
    return decide(True), decide(False)


def witnesses(rows, settings):
    from .body_identity import independent, quality
    unique = independent(rows, settings, presorted=True)
    metadata = [quality(r) for r in unique]
    shots = {q['view_shot'] for q in metadata if type(q.get('view_shot')) is int}
    from .body_perspectives import orientation_measurement
    import json
    views = set()
    for row in unique:
        person = json.loads(row['quality']).get('person') or {}
        if len(person.get('keypoints', ())) == 17:
            label = orientation_measurement(person)['label']
            if label != 'unknown':
                views.add(label)
    return unique, dict(input=len(rows), independent=len(unique), shots=len(shots), views=len(views),
                        three_witnesses=len(unique)>=3, two_shots=len(shots)>=2)


def gallery(db, config, scans, labels, contract):
    from .body_identity import Scores, _prepare_vectors, quality
    from .body_numeric import body_similarity
    from .person_anchor import body_gate, pixels
    from .face_landmark_fallback import body_face_sql
    settings = config.data['sapiensid']['identities']
    counts, results, supports, recovery = Counter(), defaultdict(Counter), Counter(), Counter()
    from .frame_controls import BodyTiles
    tiles = BodyTiles(db)
    for scan in scans:
        args = (scan['id'], contract)
        cues = [c for c, in db.execute('SELECT DISTINCT cue FROM body_observations '
                'WHERE scan=? AND contract=? ORDER BY cue LIMIT 2', args)]
        scores = Scores(config)
        banks, support, probes = defaultdict(list), defaultdict(list), defaultdict(set)
        sql = ('SELECT '+body_face_sql(settings=settings)+',b.id,b.scan,b.cue,b.seconds,b.face,b.quality,'
               'b.embedding,b.rejected,o.embedding face_embedding,o.rejected face_rejected,'
               'o.dimensions face_dimensions FROM body_observations b LEFT JOIN observations o ON o.id=b.face '
               'WHERE b.scan=? AND b.contract=? ORDER BY b.cue,b.id')
        used = 0
        for raw in db.execute(sql, args):
            row = dict(raw)
            if row['id'] not in labels:
                continue
            tiles.mark(row)
            owner = labels[row['id']]
            gate = body_gate(row, settings)
            size = pixels(row['quality'])
            band = 'unknown' if size is None else 'lt100' if size < 100 else '100_107' if size < 108 else 'ge108'
            counts['source_'+band] += 1
            seed = row['cue'] in cues
            counts['reference_slots' if seed else 'query_slots'] += 1
            if row['embedding'] is None or row['rejected'] is not None:
                counts['unavailable_'+band] += 1
                continue
            used += len(row['quality']) + 3*(len(row['embedding'])+len(row['face_embedding'] or b'')) + 4096
            if used > config.data['sapiensid']['execution']['reference_bytes']:
                raise ValueError('Gallery audit exceeds scene reference budget.')
            _prepare_vectors([row])
            if gate['eligible']:
                support[owner].append(row)
                if seed:
                    banks[owner].append(row)
            if seed:
                continue
            body, hybrid = {}, {}
            for person, refs in banks.items():
                unique, _ = witnesses(refs, settings)
                independent, _ = witnesses([*unique, row], settings)
                if not unique or len(independent) <= len(unique):
                    continue
                body[person] = sum(float(body_similarity(scores, row, r)) for r in unique)/len(unique)
                face = row['_face_vector']
                faces = [r['_face_vector'] for r in unique if r['_face_vector'] is not None]
                if face is not None and faces:
                    hybrid[person] = .5*(body[person]+sum(float(face @ ref) for ref in faces)/len(faces))
            if owner not in body:
                counts['no_independent_owner_reference'] += 1
                continue
            mode = gate['reason'] or 'eligible'
            for kind, bank in [('body',body), ('hybrid',hybrid)]:
                if set(bank) != set(body):
                    counts['hybrid_incomplete'] += 1
                    continue
                closed, opened = paired(bank, owner, settings['match_threshold'], settings['ambiguity_margin'])
                for group in ('all', band, mode):
                    results[kind+'_'+group][closed+'/'+opened] += 1
                shot = quality(row).get('view_shot')
                if kind == 'body' and closed == 'correct' and type(shot) is int:
                    probes[owner,band].add(shot)
        for rows in support.values():
            _, metrics = witnesses(rows, settings)
            supports.update(metrics)
        for (_, band), shots in probes.items():
            if len(shots) >= 2:
                recovery[band] += 1
    return dict(protocol='First two occupied cues frozen per scene. Closed/open pairs. Hybrid is a 50/50 cosine probe.',
                counts=dict(counts), query_results={k:dict(v) for k,v in results.items()},
                witness_totals=dict(supports), recovered_across_shots=dict(recovery))


def audits(db, config, scans, labels, scope, measure_gallery, limit, stable):
    from .body_reports import observation_contract, observations
    from .offline_evaluation import evaluate
    from .body_observations import contract
    current = observation_contract(db, config)
    by_scene = defaultdict(dict)
    for oid, scene in observations(db, config, [s['id'] for s in scans]).items():
        if oid in labels:
            by_scene[scene][oid] = labels[oid]
    if not by_scene:
        raise ValueError('Body audit requires labelled body observations.')
    pose = config.data['sapiensid']['pose']
    base = config.data['sapiensid']['identities']['match_threshold']
    result = dict(body_protocol=dict(version=1, contract=current, baseline=base,
        pose={k:pose.get(k) for k in ('backend','pmpose_variant','keypoint_score_threshold',
                                     'pmpose_presence_threshold','pmpose_visibility_threshold')},
        unlabelled_scenes=len(scans)-len(by_scene)))
    if measure_gallery:
        result['gallery_audit'] = gallery(db, config, scans, labels, current)
    if limit is None:
        return result
    if type(limit) is not int or limit < 0:
        raise ValueError('The training false pair limit must be nonnegative.')
    variants, samples = {}, {}
    for value in GRID:
        if value == base:
            continue
        data = plain(config.data)
        data['sapiensid']['identities']['match_threshold'] = value
        variant = replace(config, data=data)
        if contract(variant) != current:
            raise ValueError('Body sweep changed collection contract.')
        variants[str(value)] = variant
    for scene, truth in by_scene.items():
        run = evaluate(config, truth, scenes=[scene], scope=scope, variants=variants,
                       source_snapshot=db, batch_sizes=(0,), stable_body_order=stable)
        samples[scene] = {}
        for name, m in run['metrics']['runs'].items():
            decisions = run['trials'][name]['decisions']
            seen = {truth[k] for k,v in decisions.items() if v['accepted_identity'] is not None}
            assigned = m['assigned']
            possible = sum(n*(n-1)//2 for n in Counter(truth.values()).values())
            samples[scene][name.removesuffix('/joint')] = dict(true_pairs=round((m['pair_recall'] or 0)*possible),
                false_pairs=m['false_merge_pairs'], splits=m['false_split_pairs'], assigned=assigned,
                missed_identities=len(set(truth.values())-seen), missed_observations=len(truth)-assigned, empty_films=int(not assigned))
    result['body_holdout'] = validate(samples, {k:set(v.values()) for k,v in by_scene.items()}, limit)
    return result
