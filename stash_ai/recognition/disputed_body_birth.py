"""Abstain on a minimal body core when both unassigned faces point back to a known owner."""


def dispute(group, seeds, scores, config):
    """Negative evidence only. Never assign either face or bypass a face veto."""
    from .body_identity import copresent, independent
    settings=config.data['sapiensid']['identities']
    if (len(group)!=2 or settings['min_support']!=2 or not seeds
            or any(r.get('face_person') or not r.get('face') or r.get('_face_vector') is None for r in group)
            or len(independent(group,settings))!=2 or group[0]['face']==group[1]['face']):
        return
    recognition=config.data['recognition']
    face_floor=max(recognition['match_threshold'],config.data['clustering']['cohesion_threshold'])
    body_floor=max(.20,settings['match_threshold'])
    margin=max(.02,recognition['ambiguity_margin'],settings['ambiguity_margin'])
    required=max(4,settings['attach_min_support'])
    votes=[]
    for query in group:
        ranks=[]
        for owner,bank in seeds.items():
            faces=[r for r in bank if r.get('_face_vector') is not None]
            if not faces:
                continue
            best=max(scores.face_similarity(query['_face_vector'],r['_face_vector']) for r in faces)
            mean,low=scores.compare([query],faces)
            ranks.append((mean,low,best,owner,faces))
        if not ranks:
            return
        mean,low,best,owner,bank=max(ranks,key=lambda x:x[0])
        if (mean<body_floor or low<max(settings['match_threshold'],settings['cohesion_threshold'])
                or best<face_floor or copresent(group,bank)
                or any(mean-b<margin or best-f<margin for b,_,f,p,_ in ranks if p!=owner)):
            return
        refs=independent(bank,settings)
        if len(refs)<required:
            return
        votes.append(dict(query_owner=owner,score=mean,minimum=low,face_score=best,
                          threshold=body_floor,face_threshold=face_floor,required_margin=margin,
                          independent_support=len(refs),witness_ids=[r['id'] for r in refs[:8]]))
    if votes[0]['query_owner']==votes[1]['query_owner']:
        return votes
