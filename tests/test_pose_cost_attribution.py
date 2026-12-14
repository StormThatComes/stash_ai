from PIL import Image
from stash_ai.recognition import rf_seg_batch, rf_workflow
from stash_ai.recognition.profiling import pipeline_scope, pipeline_snapshot
from tests.test_recognition_rf_seg_batches import owner


def test_rf_scalar_and_batch_exclude_sam_timers():
    model, source = owner()
    with Image.new('RGB',(160,100)) as image, pipeline_scope(True):
        rf_workflow.extract(model,image,None)
        rf_seg_batch.forward(source,[image,image],3)
        stages = pipeline_snapshot()['stages']
        assert 'sam_image_embedding' not in stages
        for key in ('rf_seg_total','rf_seg_prepare','rf_seg_forward','rf_seg_postprocess'):
            assert stages[key]['calls']==2
