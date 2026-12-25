from stash_ai.recognition.body_report_policy import membership_counts,profile
from stash_ai.recognition.config import load
from stash_ai.recognition.fragmentation_homogeneity import Review
from stash_ai.recognition.fragmentation_records import obs
import json
import pytest


def test_linked_counts_and_safe_profile(tmp_path):
    c=load(root=tmp_path)
    p=profile(c)
    assert 'pose.keypoint_score_threshold' in p and str(tmp_path) not in json.dumps(p)
    body=dict(identities=[dict(person='p',status='accepted',observations=13),dict(person='w',status='withheld',observations=5)])
    counts=membership_counts([dict(identity_id='p',observations=2)],body)
    assert counts['unique_identities']==1 and counts['body']['assigned']==13


def test_mixed_groups_do_not_leak_labels():
    review=Review(dict(splits=[dict(identity='x',different_people=[obs('a'),obs('b')])]),dict(a='private',b='other',c='private'))
    for i,k in enumerate('abc'):
        review.add(dict(id=obs(k),scene='1',kind='body',cue=i,member='x' if i<2 else 'y'))
    report=review.report()
    assert report['truth_metrics']['false_merge_pairs']==report['truth_metrics']['false_split_pairs']==1
    assert report['builder_splits'][0]['collision']
    assert 'private' not in json.dumps(report)
    with pytest.raises(ValueError):
        Review({},dict(a='unknown')).report()
