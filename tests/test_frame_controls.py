import json
from benchmarks.frame_controls import compare
from stash_ai.recognition.frame_controls import control


def body(oid, x=2, y=4, pose=1, score=.9, source='source-secret'):
    scan = dict(scene='12', input_sha=source, id=oid)
    person = dict(bounds=[0,0,9,y], keypoints=[[pose,2]],
                  pose_refinement=dict(detector_bounds=[x,0,9,4]))
    locator = control(scan, dict(cue=0, seconds=.5), person, dict(pixel_digest='crop-secret'))
    return dict(id=oid, kind='body', control=locator, mask_stats=dict(mask_pixels=y),
                quality=dict(kim=dict(blur=score)))


def test_changes_do_not_break_alignment():
    old, new = body('old'), body('new', y=6, pose=3, score=.5)
    assert 'secret' not in json.dumps(old)
    assert old['control']['detector'] == [2,0,9,4]
    diff = compare([old, body('other', x=0)], [new])
    assert diff['matched'] == 1 and diff['changes'] == dict(kim=1, crop=1, area=1, pose=1)
    assert diff['review'][0]['before'] == ['other']


def test_ambiguous_or_legacy_rows_never_resort_to_labels():
    for a,b in (([body('a'), body('b')], [body('a')]), ([body('a')], [body('a'),body('b')])):
        assert compare(a,b)['review'][0]['reason'] == 'ambiguous'
    assert compare([body('a')], [body('a', source='different')])['matched'] == 0
    assert compare([dict(kind='body',id='old')], [])['missing_locator']['before'] == ['old']
    assert control(dict(scene=1,input_sha='s'), dict(cue=1,seconds=0),
                   dict(bounds=[0,0,10,5], pose_refinement={'mask_valid':True}), {})['detector'] is None
