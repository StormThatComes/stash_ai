"""Prioritise repeat detection on original disputed VTT cues. No catalogue writes."""
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
import argparse
import json
import sys
import time
from zipfile import ZipFile

from .fixed_controls import location, samples


def queue(path, per_scene=4):
    if per_scene < 1:
        raise ValueError('Specify a positive per-scene cue limit.')
    events, stats = {}, defaultdict(Counter)
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json')) if 'goals.json' in archive.namelist() else {}
        disputes = {oid for label in goals.get('observation_exclusions',())
                    for oid in label.get('physical_sample',())}
        for r in samples(archive):
            if r['kind']!='body':
                continue
            q,d = r['quality'],r.get('decision') or {}
            info = q.get('single_box_review') or {}
            signal = info.get('signal') or q.get('merged_pose_risk')
            counts = stats[str(q.get('detected_people','unknown'))]
            if signal:
                counts[signal]+=1
            counts['bodies']+=1
            counts['separated']+=int(bool(info.get('separated')))
            counts['additional_calls']+=(q.get('foreground_probe') or {}).get('extra_calls',0)
            counts['alternate_requested']+=int(bool(info.get('alternate_requested')))
            counts['auxiliary']+=int(d.get('reason')=='separated_masked_attachment')
            disputed = r.get('id') in disputes or r.get('face') in disputes
            if not disputed and not signal and q.get('query_only_reason')!='unresolved_single_box' and d.get('reason') not in (
                    'body_copresence_conflict','unconfirmed_contact_face','conflicting_body_inputs',
                    'body_owner_unconfirmed','joint_body_claim','ambiguous_or_insufficient_face_body_bank'):
                continue
            key = r['scene'], r['cue']
            item = events.setdefault(key,dict(scene=key[0],cue=key[1],priority=0,reasons=Counter(),owners=[]))
            item['reasons'][signal or d.get('reason') or 'unknown']+=1
            if disputed:
                # Selection for a manual measurement only. Labels never enter
                # detection, mask ranking, bank scoring or assignment.
                item['reviewed_dispute'] = True
            m = d.get('measurements') or {}
            item['priority']+=1+min(8,m.get('independent_support') or d.get('witness_count') or 0)
            if (d.get('outside_shot') or {}).get('other_collision_cues')==0:
                item['priority']+=10
            if r.get('member'):
                item['owners'].append(r['member'])
    groups = defaultdict(list)
    for row in events.values():
        groups[row['scene']].append(row)
    def order(item):
        important = item.get('reviewed_dispute') or item['reasons']['joint_body_claim']>=2
        return not important,-item['priority'],item['cue']
    result = [r for s in sorted(groups) for r in sorted(groups[s],key=order)[:per_scene]]
    return dict(candidates=len(events),queued=len(result),by_people=dict(stats),cues=result)


def compare_owners(result, before, after):
    def index(path):
        wanted = {(r['scene'],r['cue']) for r in result['cues']}
        records = defaultdict(lambda:defaultdict(list))
        with ZipFile(path) as archive:
            for r in samples(archive):
                key = (r['scene'],r['cue'])
                if key in wanted and r['kind']=='body':
                    records[key][location(r)].append((r['quality'].get('kim'),r.get('member'),
                                                       (r.get('decision') or {}).get('reason')))
        return records
    left,right = index(before),index(after)
    for cue in result['cues']:
        key = cue['scene'],cue['cue']
        outcomes = Counter()
        for loc in left[key].keys()|right[key].keys():
            a,b = left[key][loc],right[key][loc]
            if not a or not b:
                outcomes['missing' if not b else 'new']+=1
            elif not loc or len(a)!=1 or len(b)!=1:
                outcomes['ambiguous']+=1
            elif a[0][0]!=b[0][0]:
                outcomes['measurement_changed']+=1
            elif a[0][1] is None or b[0][1] is None:
                outcomes['lost' if a[0][1] else 'new_assignment' if b[0][1] else 'unassigned']+=1
            else:
                outcomes['same_id' if a[0][1]==b[0][1] else 'id_changed']+=1
        cue['identity_replay'] = dict(changes=outcomes,
            conflicts=[sum(r[2]=='body_copresence_conflict' for values in bank[key].values() for r in values)
                       for bank in (left,right)])


def variants(config, factors):
    from stash_ai.recognition.detection_parameters import apply_edits
    if factors:
        for area in (False,True):
            for pair in (False,True):
                edits = dict(rf_single_box_risk=False,rf_unsupported_area=area,rf_partial_pair_torso=pair)
                yield f'area_{int(area)}_pair_{int(pair)}',apply_edits(config,{'pose.mask.'+k:v for k,v in edits.items()},
                                                                     detection_preview=True)[0]
    else:
        mask = config.data['sapiensid']['pose']['refinement']
        if not (mask['enabled'] and mask.get('rf_mask_first')):
            raise ValueError('Use an enabled RF mask-first configuration for SAM 3D Body review.')
        edits = dict(rf_contact_recovery=True,rf_contact_rank=True,
                     rf_contact_mesh=True,rf_contact_mesh_anny=False,rf_contact_mesh_pose_ranking=True,
                     rf_contact_mesh_mask_conditioning=True,rf_contact_mesh_mode='dual',
                     rf_contact_mesh_rgb_verification=True)
        for fov in (False,True):
            changes = dict(edits,rf_contact_mesh_fov=fov)
            yield 'dual_fov_'+str(int(fov)),apply_edits(config,{'pose.mask.'+k:v for k,v in changes.items()},
                                                        detection_preview=True)[0]


def mesh_results(value):
    if isinstance(value,dict):
        if 'mesh_scores' in value:
            yield {k:value.get(k) for k in ('mesh_scores','mesh_selected','mesh_compare_skip')}
        for child in value.values():
            yield from mesh_results(child)
    elif isinstance(value,(list,tuple)):
        for child in value:
            yield from mesh_results(child)


def detect(result, config, factors, services=None, factory=None):
    """Reuse a detector within each variant. Never feed an annotation back in."""
    from stash_ai.recognition.detection_session import load_detector, detector_factory, open_scene, read_cue, trial_image
    from stash_ai.recognition.detection_audit import render_frame
    from stash_ai.recognition.run import Services
    services = services or Services()
    if not result['cues']:
        return
    for name,current in variants(config,factors):
        with closing(load_detector(services,current,factory or detector_factory,lambda x:print(x,file=sys.stderr))) as detector:
            for scene,items in groupby(result['cues'],key=lambda x:x['scene']):
                with open_scene(services,current,scene) as source:
                    for item in items:
                        frame = read_cue(source,scene,item['cue'])
                        with closing(frame.image),trial_image(frame,detector) as image:
                            import torch
                            use_cuda = torch.cuda.is_available()
                            if use_cuda:
                                start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                                start.record()
                            t = time.perf_counter()
                            with render_frame(image,detector,scene,frame.index,frame.cue) as (_,row):
                                if use_cuda:
                                    end.record()
                                    end.synchronize()
                                refs = [p.get('pose_refinement') or {} for p in row['people']]
                                item.setdefault('trials',{})[name] = dict(seconds=time.perf_counter()-t,
                                    cuda_interval_ms=start.elapsed_time(end) if use_cuda else None,
                                    face_associations=[f.get('person_index') for f in row['faces']],
                                    conflicts=sum(bool(r.get('mask_conflict')) for r in refs),
                                    signals=[r.get('rf_pose',{}).get('merged_signal') for r in refs],
                                    mesh=list(mesh_results(refs)),
                                    owner_change='requires_identity_replay')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--per-scene',type=int,default=4)
    parser.add_argument('--detect',metavar='YAML')
    parser.add_argument('--after',metavar='ZIP',help='Compare owner IDs from an independent recognition export')
    parser.add_argument('--risk-factors',action='store_true')
    args=parser.parse_args()
    result=queue(args.archive,args.per_scene)
    if args.after:
        compare_owners(result,args.archive,args.after)
    if args.detect:
        from stash_ai.recognition.config import load
        detect(result,load(args.detect,detection_preview=True),args.risk_factors)
    print(json.dumps(result,indent=2))
