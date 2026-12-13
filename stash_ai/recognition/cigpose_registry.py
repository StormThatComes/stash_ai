"""Pinned COCO17 CIGPose-L assets and inference identity. No ML imports."""
SOURCE_REVISION = '7086d7907e93fe15dce3ede7967aabe5af8c88ec'
NAME = 'cigpose-l_coco_384x288-best_389e.pth'
URL = ('https://drive.usercontent.google.com/download?'
       'id=14GUos6gnw3Rm78SPPIb48DnK5gzhzFAb&export=download&confirm=t')
SIZE = 385489106
SHA256 = 'ba0cadc64b744d1cd584763b44352471fba55530846d23054abd7a8667069983'
INPUT_SIZE = (288, 384)
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
FLIP = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)


def configured_contract(config):
    from .pose_crop_policy import contract_fields
    return dict(inference='cigpose-l-coco17-simcc-flip-v1', source_revision=SOURCE_REVISION,
                sha256=SHA256, input_size=INPUT_SIZE, score='simcc_confidence',
                forward_precision=config.data['execution'].get('cigpose_precision', 'fp32'),
                **contract_fields(config.data['sapiensid']['pose']))
