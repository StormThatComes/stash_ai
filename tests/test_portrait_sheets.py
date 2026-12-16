from collections import OrderedDict
import json
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.portrait_pipeline import SourceOwner,signature
from stash_ai.recognition.profiling import pipeline_scope,pipeline_snapshot
from tests.test_recognition_vtt_pipeline import config,MediaClient


def test_over_budget_sheet_decodes_once_in_rank_order(tmp_path):
    c=config(tmp_path)
    client=MediaClient()
    with SpriteInput(client,client.scene,c) as source:
        source.portrait_sheet_bytes=1
        def row(i):
            cue=source.cues[i]
            return dict(id=str(i),scan='s',cue=i,seconds=cue.start,source=cue.image,
                        rect=json.dumps(cue.rect),input_sha=source.fingerprint,geometry='{}',
                        quality='{}',dimensions=0,embedding=None)
        samples=[row(i) for i in (2,0,1)]
        with pipeline_scope(True):
            owner=SourceOwner.__new__(SourceOwner)
            owner.image_bytes=0
            owner.limit=4*3*160*160*3
            owner.images=OrderedDict()
            owner.lookahead=[('scene',r) for r in samples]
            with owner._materialize(source,'scene',samples[0]) as first:
                actual = [first.tobytes()]
                for r in samples[1:]:
                    with owner.images.pop(signature(r)) as image:
                        actual.append(image.tobytes())
            stats=pipeline_snapshot()['counts']
            assert stats['sprite_decodes']==stats['portrait_sheet_unique']==1
            assert stats['sprite_skip_portrait_limit']==1
            assert stats['portrait_sheet_grouped_crops']==3
            assert stats['portrait_sheet_avoided_decodes']==2
        for r,pixels in zip(samples,actual):
            with source.thumbnail(r['cue']) as image:
                assert image.tobytes()==pixels


def test_empty_batch_never_decodes():
    with pipeline_scope(True):
        owner=SourceOwner.__new__(SourceOwner)
        owner.prime([])
        assert not pipeline_snapshot()['counts']
