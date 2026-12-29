from types import SimpleNamespace

import pytest

from stash_ai.inference.sprites import fetch_cues
from stash_ai.recognition.config import load
from stash_ai.recognition.media import SpriteInput
from stash_ai.vtt import parse_vtt_cues
from tests.helpers.recognition import Response


def vtt(image):
    return f'WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n{image}#xywh=0,0,32,32\n'


@pytest.mark.parametrize('image', ['', ' ', '\t'])
@pytest.mark.parametrize('override', [False, True])
def test_blank_image_rejected_before_any_sheet_download(tmp_path, image, override):
    paths = {'vtt': '/vtt'} | ({'sprite': '/sprite'} if override else {})
    calls = []
    def get_media(url):
        calls.append(url)
        assert url == 'http://stash/vtt'
        return vtt(image).encode()
    client = SimpleNamespace(url='http://stash', get_media=get_media,
                             media=SimpleNamespace(get=lambda url, **kw: Response(get_media(url))))
    with pytest.raises(ValueError, match='nonempty sprite image'):
        parse_vtt_cues(vtt(image))
    with pytest.raises(ValueError, match='nonempty sprite image'):
        fetch_cues(SimpleNamespace(STASH_URL=client.url, MAX_FRAMES_PER_SCENE=0), client, paths)
    with pytest.raises(ValueError, match='nonempty sprite image'):
        SpriteInput(client, {'paths': paths}, load(root=tmp_path))
    assert calls == ['http://stash/vtt', 'http://stash/vtt']


@pytest.mark.parametrize('multiple', [False, True])
@pytest.mark.parametrize('override', [False, True])
def test_normal_single_and_multiple_sheet_references_keep_resolution(multiple, override):
    text = vtt('sprite1.jpg')
    if multiple:
        text += '\n00:00:01.000 --> 00:00:02.000\nsprite2.jpg#xywh=pixel:32,0,32,32\n'
    paths = {'vtt': '/media/thumbs.vtt'} | ({'sprite': '/sprite'} if override else {})
    client = SimpleNamespace(get_media=lambda url: text.encode())
    cues, total = fetch_cues(SimpleNamespace(STASH_URL='http://stash', MAX_FRAMES_PER_SCENE=0), client, paths)
    assert total == (2 if multiple else 1)
    assert cues[0].image == ('http://stash/sprite' if override and not multiple else 'http://stash/media/sprite1.jpg')
    if multiple:
        assert cues[1].image == 'http://stash/media/sprite2.jpg' and cues[1].start == 1


@pytest.mark.parametrize('bad', [
    '00:00:01.000 -> 00:00:02.000\nsheet.jpg#xywh=0,0,32,32',
    'cue-2\nsheet.jpg#xywh=0,0,32,32',
    '00:00:01.000 --> 00:00:02.000\nsheet.jpg#xywh=0,0,32,32\nbad.jpg#xywh=0,0,32',
    '00:00:01.000 --> 00:00:02.000\nsheet.jpg#xywh=bad#xywh=0,0,32,32',
    '00:00:01.000 --> 00:00:02.000\nsheet.jpg#xywh=0,0,32,32\n00:00:02.000 -> 00:00:03.000',
])
@pytest.mark.parametrize('override', [False, True])
def test_bad_cue_between_valid_cues_stops_both_pipelines_before_sampling_or_sprite_reads(tmp_path, bad, override):
    paths = {'vtt': '/vtt'} | ({'sprite': '/sprite'} if override else {})
    text = vtt('one.jpg') + '\n' + bad + '\n\n00:00:03.000 --> 00:00:04.000\none.jpg#xywh=32,0,32,32\n'
    calls = []

    def read(url):
        calls.append(url)
        assert url == 'http://stash/vtt'
        return text.encode()

    client = SimpleNamespace(url='http://stash', get_media=read,
                             media=SimpleNamespace(get=lambda url, **kw: Response(read(url))))
    with pytest.raises(ValueError, match='VTT'):
        fetch_cues(SimpleNamespace(STASH_URL=client.url, MAX_FRAMES_PER_SCENE=1), client, paths)
    with pytest.raises(ValueError, match='VTT'):
        SpriteInput(client, {'paths': paths}, load(root=tmp_path))
    assert calls == ['http://stash/vtt', 'http://stash/vtt']


def test_metadata_cue_ids_settings_and_reused_rectangles_preserve_coverage():
    text = ('\ufeffWEBVTT thumbnail preview\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:0\n\n'
            'NOTE Example image\nignored.png#xywh=0,0,16,16\n\n'
            'STYLE\n::cue { color: lime; }\n\nREGION\nid:fred\nwidth:80%\n\n'
            'frame 1\n00:00.000 --> 00:01.000 align:start\na.jpg#xywh=0,0,16,16\n\n'
            'frame 2\n00:01.000 --> 00:02.000 region:fred\na.jpg#xywh=pixel:0,0,16,16\n')
    assert [(cue.start, cue.end, cue.rect) for cue in parse_vtt_cues(text.replace('\n', '\r\n'))] == [
        (0, 1, (0, 0, 16, 16)), (1, 2, (0, 0, 16, 16))]


def test_warm_media_cache_revalidates_broken_vtt_and_can_recover_at_same_url(tmp_path):
    from tests.helpers.recognition import MediaClient

    client = MediaClient(count=2, independent=True)
    config = load(root=tmp_path)
    url = client.url + 'vtt/1.vtt'
    good = client.data[url]
    broken = good.replace(b'00:00:01.000 -->', b'00:00:01.000 ->')
    sequence = iter([(good, '"ok"'), (broken, '"bad"'), (None, '"bad"'), (good, '"fixed"')])
    validators = []

    def fetch(uri, **kwargs):
        if uri != url:
            return client.get(uri, **kwargs)
        validators.append(kwargs.get('headers', {}).get('If-None-Match'))
        content, tag = next(sequence)
        response = Response(content)
        response.headers = {'ETag': tag}
        if content is None:
            response.status_code = 304
        return response

    client.media.get = fetch
    with SpriteInput(client, client.scene, config) as source:
        original = source.fingerprint
        assert source.coverage['total_cues'] == 2
    for _ in range(2):
        with pytest.raises(ValueError, match='VTT'):
            SpriteInput(client, client.scene, config)
    assert len(client.calls) == 1
    with SpriteInput(client, client.scene, config) as source:
        assert source.fingerprint == original
        assert len(list(source.frames())) == 2
    assert validators == [None, '"ok"', '"bad"', '"bad"']


def test_webvtt_header_can_describe_sprites_and_cue_ids_are_not_metadata_blocks():
    cues = parse_vtt_cues('WEBVTT example.png#xywh=0,0,1,1\n\n'
                          'STYLE preview\n00:00.000 --> 00:01.000\na.jpg#xywh=0,0,16,16\n\n'
                          'REGION top\n00:01.000 --> 00:02.000\na.jpg#xywh=16,0,16,16\n')
    assert [cue.start for cue in cues] == [0, 1]


def test_broken_cue_prepended_to_valid_timing_is_not_a_cue_id():
    text = (vtt('one.jpg') + '\n00:00:01.000 -> 00:00:02.000\nsheet.jpg#xywh=0,0,32,32\n'
            '00:00:02.000 --> 00:00:03.000\nsheet.jpg#xywh=32,0,32,32\n')
    with pytest.raises(ValueError, match='VTT'):
        parse_vtt_cues(text)
