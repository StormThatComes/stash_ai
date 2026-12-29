"""Frame sampling must retain the facts used by coverage and shot continuity."""
import json

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.scanning import scan_scene
from tests.helpers.recognition import Backend, MediaClient
from tests.test_recognition_body_collection import settings


def source(c, starts):
    client = MediaClient()
    text = 'WEBVTT\n\n' + '\n\n'.join(
        f'00:00:{s:02d}.000 --> 00:00:{s+1:02d}.000\nsprite.jpg#xywh=0,0,160,160' for s in starts)
    client.data[client.url + 'vtt/1.vtt'] = text.encode()
    return SpriteInput(client, client.scene, c)


def test_one_sample_preserves_original_vtt_coverage_when_middle_position_is_unchanged(tmp_path):
    c = settings(tmp_path)
    c.data['execution']['max_cues'] = 1
    with FaceDatabase(c.database) as state:
        scans = []
        for starts in ([0, 1], [0, 1, 2]):
            with source(c, starts) as media:
                assert media.manifest['source_cues'] == [1]
                scan, _ = scan_scene(state, 'scope', {'id': '1'}, c, 'ns', media, Backend)
                scans.append(scan)
                coverage = state.connection.execute('SELECT coverage FROM scans WHERE id=?', (scan,)).fetchone()[0]
                assert json.loads(coverage) == media.coverage
        assert scans[0] != scans[1]


def test_uncaptured_timing_can_change_gap_without_moving_sampled_frames(tmp_path):
    c = settings(tmp_path)
    c.data['execution']['max_cues'] = 4
    observed = []
    with FaceDatabase(c.database) as state:
        for middle in (6, 7, 8):
            with source(c, [0, 5, middle, 9, 10]) as media:
                assert media.manifest['source_cues'] == [0, 1, 3, 4]
                assert media.origins[1][2] == (middle != 7)
                scan, hit = scan_scene(state, 'scope', {'id': '1'}, c, 'ns', media, Backend)
                quality = state.connection.execute('SELECT quality FROM observations WHERE scan=? AND cue=1',
                                                   (scan,)).fetchone()[0]
                observed.append((hit, json.loads(quality)['source_gap'], json.loads(quality)['transition_verified']))
        assert observed == [(False, True, False), (False, False, True), (True, True, False)]
