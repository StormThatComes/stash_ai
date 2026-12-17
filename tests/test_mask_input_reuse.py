from contextlib import closing

import numpy as np
from PIL import Image

from stash_ai.recognition import body_collection
from stash_ai.recognition.body_plan_timing import worker_scope
from stash_ai.recognition.body_seed_modes import FrozenSeeds
from stash_ai.recognition.owner_probe import review
from stash_ai.recognition.inference_cache import Store, using
from stash_ai.recognition.profiling import pipeline_scope, pipeline_snapshot
from tests.test_recognition_body_mask_overlap import person


def test_switch_only_reuses_measurements_of_the_real_source(tmp_path):
    rgb=np.random.default_rng(42).integers(0,256,(96,80,3),dtype=np.uint8)
    row=person([0,0,80,96],np.indices((96,80))[1]<60)
    settings=dict(min_person_pixels=1,min_keypoints=1,min_sharpness=0,max_overlap=1)
    def evaluate(store):
        with Image.fromarray(rgb) as image, pipeline_scope(True), using(store):
            result=body_collection.quality(image,row,[row],settings)
            return result,pipeline_snapshot()['counts']

    with closing(Store(tmp_path/'cache', 32*1024**2)) as cache:
        full,_=evaluate(cache)
        row['pose_refinement']['encoder_mask']=row['pose_refinement']['overlap_mask']
        masked,counts=evaluate(cache)
        assert masked==evaluate(None)[0]
        assert full[0]['pixel_digest']==masked[0]['source_pixel_digest']
        assert full[0]['pixel_digest']!=masked[0]['pixel_digest']
        for field in ('portrait','outline'):
            assert counts['inference_body_quality_'+field+'_hits']==1
        for field in ('blur','edges','signature'):
            assert counts['inference_body_quality_'+field+'_misses']==1
        rgb[:]=0
        _,counts=evaluate(cache)
        assert counts['inference_body_quality_outline_misses']==1
        assert counts['inference_body_quality_portrait_misses']==1


def test_worker_profiles_are_isolated_and_numeric():
    counters={}
    with worker_scope(counters):
        bank=FrozenSeeds({},None,dict(match_threshold=0,cohesion_threshold=0))
        assert not bank.rank({},None)
        review([],{},bank)
    review([],{},bank)
    for name in ('body_bank_build','body_bank_rank','body_owner_audit'):
        assert counters[name+'_calls']==1 and counters[name+'_seconds']>=0
        assert counters[name+'_errors']==0


def test_cache_size_separate_from_recognition_database(tmp_path):
    from stash_ai.recognition.profile_resources import ResourceProbe
    path = tmp_path/'sample.db'
    path.write_bytes(b'db')
    (tmp_path/'sample.db.inference-cache.sqlite').write_bytes(b'1234')
    (tmp_path/'sample.db.inference-cache.sqlite-journal').write_bytes(b'56')
    gauges, _ = ResourceProbe(path,None,include_scratch=False).read()
    assert gauges['database_file_bytes']==2 and gauges['inference_cache_file_bytes']==6
