from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from stash_ai.recognition.pose_masks import PoseMasks
from stash_ai.recognition.pose_refinement_config import defaults


def test_generic_mask_preserves_geometry_and_marks_unknown_visibility():
    xy = np.zeros((1,17,2)); xy[0] = [20,20]
    xy[0,5] = [15,30]; xy[0,6] = [25,30]
    scores = np.full((1,17),.9)
    pose = SimpleNamespace(batch_size=1,predict_many=lambda frames:[(xy,scores)])
    mask = np.ones((50,50),bool)
    segmenter = SimpleNamespace(frame=lambda image: __import__('contextlib').nullcontext(),
                                predict=lambda *args:(mask,.99))
    model = PoseMasks(pose,segmenter,dict(defaults(),enabled=True))
    with Image.new('RGB',(50,50)) as image:
        result = model.predict(image,[[0,0,50,50]])
    np.testing.assert_array_equal(result[0],xy)
    assert result[3][0]['status'] == 'masked'
    assert result[3][0]['visibility_measured'] is False
    assert result[3][0]['overlap_mask']


def test_generic_copied_skeleton_is_suppressed_without_measured_visibility():
    from stash_ai.recognition.pose_masks import ConfidencePose
    from stash_ai.recognition.pose_deduplication import DeduplicatedPMPose
    from stash_ai.recognition.pose_deduplication_config import defaults as dedup_defaults
    from tests.test_recognition_pose_refinement import pose_points
    xy=np.array([pose_points()]*2); scores=np.full((2,17),.9)
    pose=ConfidencePose(SimpleNamespace(predict_many=lambda frames:[(xy,scores)]))
    model=DeduplicatedPMPose(pose,dedup_defaults())
    with Image.new('RGB',(100,100)) as image:
        result=model.predict(image,[[0,0,100,100]]*2)
    assert result[-1]['kept_indices']==[0] and result[0].shape==(1,17,2)


def test_generic_sam_and_optional_second_pass_keep_cross_frame_batches():
    from stash_ai.recognition.pose_masks import ConfidencePose
    from stash_ai.recognition.pose_crop_policy import active_policy
    class Raw:
        batch_size=4
        def __init__(self):self.calls=[]
        def predict_many(self,frames):
            self.calls.append((len(frames), active_policy('detector_box')))
            return [(np.tile([[[20.,20.]]],(len(boxes),17,1)),np.full((len(boxes),17),.9))
                    for image,boxes in frames]
    class SAM:
        def __init__(self):self.calls=[]
        def predict_frames(self,requests):
            self.calls.append(len(requests))
            return [[(np.ones((im.height,im.width),bool),.99) for _ in prompts] for im,prompts in requests]
    for second in (False,True):
        raw=Raw();sam=SAM();model=PoseMasks(ConfidencePose(raw),sam,dict(defaults(),generic_second_pass=second))
        with Image.new('RGB',(50,50)) as a,Image.new('RGB',(50,50)) as b:
            results=model.predict_many([(a,[[0,0,50,50]]),(b,[[0,0,50,50]])])
        assert sam.calls == [2]
        assert raw.calls == ([(2, 'detector_box'), (2, None)] if second else [(2, 'detector_box')])
        assert all(not result[3][0]['visibility_measured'] for result in results)


@pytest.mark.parametrize(('backend', 'pose_settings', 'second_pass', 'expected_calls'), [
    ('vitpose_plus_large', {'batch_size': 4, 'vitpose_batch_size': 2}, True, [3, 2, 1]),
    ('vitpose_plus_large', {'batch_size': 3}, True, [3, 3]),
    ('sapiens', {'batch_size': 4, 'sapiens_batch_size': 1}, True, [3, 1, 1, 1]),
    ('vitpose_plus_large', {}, False, [3]),
    ('rtmo', {'detector': 'rtmo'}, False, []),
], ids=['vitpose-override', 'vitpose-inherited', 'sapiens', 'vitpose-mask-only', 'rtmo-mask-only'])
def test_resident_pose_mask_batches(monkeypatch, backend, pose_settings, second_pass, expected_calls):
    from contextlib import ExitStack, closing
    from stash_ai.recognition import sam_pose2seg, sapiens_pose, vitpose_pose
    from stash_ai.recognition.config import defaults as config_defaults
    from stash_ai.recognition.mask_backends import FrameSegmenter
    from stash_ai.recognition.resident_models import scope
    from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
    from tests.test_recognition_pose_refinement import BOX, Segmenter, pose_points

    config = SimpleNamespace(data=config_defaults())
    config.data['models']['device'] = 'cpu'
    settings = config.data['sapiensid']['pose']
    settings.update(backend=backend, **pose_settings)
    settings['refinement'].update(enabled=True, pose_second_pass=second_pass)
    config.data['execution']['sam_frame_batch_size'] = 4
    calls = []

    def predict_many(frames):
        calls.append(sum(len(boxes) for _, boxes in frames))
        return [(np.stack([pose_points() for _ in boxes]), np.full((len(boxes), 17), .95))
                for _, boxes in frames]

    class Masks(Segmenter, FrameSegmenter):
        pass

    for module in (sapiens_pose, vitpose_pose):
        monkeypatch.setattr(module, 'load', lambda *_: SimpleNamespace(predict_many=predict_many))
    monkeypatch.setattr(sam_pose2seg, 'load', lambda *_: Masks())

    with ExitStack() as stack:
        stack.enter_context(scope(config))
        model = stack.enter_context(closing(SapiensIDFaces(config, {}, load_identity=False, load_detector=False)))
        images = [stack.enter_context(Image.new('RGB', (160, 100))) for _ in range(3)]
        if backend == 'rtmo':
            for image in images:
                image._rtmo_points = [BOX], pose_points()[None], np.full((1, 17), .95)
        results = model.pose_refiner.predict_many([(image, [BOX]) for image in images])
    assert [row[3][0]['status'] for row in results] == ['refined' if second_pass else 'masked'] * 3
    assert calls == expected_calls
