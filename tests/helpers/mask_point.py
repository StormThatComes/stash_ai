"""Adversarial retained point metadata without changing the bitmap."""
import json


def invalidate(r, index, bad):
    if bad in ('conflicted','borrowed','hidden','withheld'):
        data=json.loads(r['geometry'])
        if bad=='conflicted':
            data['keypoint_states']=['visible']*17
            data['keypoint_states'][index]='conflicted'
        if bad=='borrowed':
            data['pose_refinement']['temporal_prompts']=[[index,'earlier']]
        if bad=='hidden':
            data['keypoint_visibility']=[1.]*17
            data['keypoint_visibility'][index]=0.
        if bad=='withheld':
            data['pose_refinement']['withheld_rival_joints']=[index]
        r['geometry']=json.dumps(data)
