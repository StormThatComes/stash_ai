"""Pinned PMPose B/L/H 1.0.0 assets and bbox-only COCO17 inference contract."""

from dataclasses import dataclass

REPOSITORY = 'vrg-prague/BBoxMaskPose'
REVISION = 'cfc89052cf16655a52889f1f4e1b866e74a6c19c'
SOURCE_REVISION = '49a070a6f8396147323b1c4959474077dbe2ce8e'
INPUT_SIZE = (192, 256)
HEATMAP_SIZE = (48, 64)
PADDING = 1.25
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
FLIP = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)


@dataclass(frozen=True)
class Model:
    variant: str
    width: int
    depth: int
    heads: int
    size: int
    sha256: str

    @property
    def name(self):
        return f'PMPose-{self.variant}-1.0.0.pth'

    @property
    def url(self):
        return f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/PMPose/{self.name}'

    @property
    def inference(self):
        return f'pmpose-{self.variant}-1.0.0-bbox-coco17-fp32-flip-udp-v2'


MODELS = {
    'b': Model('b', 768, 12, 12, 617696116, '23b0c1896a3ba5fd802a1cef635a3dad598e85960de57a29815a5bb3dd3ce5f7'),
    'l': Model('l', 1024, 24, 16, 1704836116, '931b2f14486c199feee57714d6ab7e162fb904495050efa4d2142306395dc250'),
    'h': Model('h', 1280, 32, 16, 3259992404, 'ca3e5577839e5ce22390d1d6409241f61526346c80086d3ee1990b503dd93635'),
}


def selected(pose):
    # Runs saved before the variant selector always used B.
    return MODELS[pose.get('pmpose_variant', 'b')]


def contract(pose):
    from .pose_crop_policy import contract_fields
    model = selected(pose)
    result = dict(repository=REPOSITORY, revision=REVISION, source_revision=SOURCE_REVISION,
                  inference=model.inference, sha256=model.sha256, score='expected_oks',
                  presence_threshold=pose['pmpose_presence_threshold'],
                  visibility_threshold=pose['pmpose_visibility_threshold'], **contract_fields(pose))

    if pose.get('refinement', {}).get('enabled', False):
        from .pose_refinement_config import contract as refinement_contract
        result['refinement'] = refinement_contract(pose['refinement'])
        result['refinement']['joint_score_floor'] = pose['keypoint_score_threshold']
        result['refinement']['joint_presence_floor'] = pose['pmpose_presence_threshold']
        if 'rf_head_retry' in result['refinement']:
            result['refinement']['joint_visibility_floor'] = pose['pmpose_visibility_threshold']
    if pose.get('deduplication', {}).get('enabled', False):
        from .pose_deduplication_config import contract as deduplication_contract
        result['deduplication'] = deduplication_contract(pose['deduplication'])
    return result
