import json
from types import SimpleNamespace

import pytest
import requests

from stash_ai.recognition.command_profile import Capture
from stash_ai.recognition.media import bounded_media
from stash_ai.recognition.profiling import pipeline_count, pipeline_scope
from stash_ai.runtime.cancellation import Cancelled
from tests.helpers.recognition import Response
from tests.test_recognition_command_profile import Probe


class Broken(Response):
    def iter_content(self, size):
        yield b'partial'
        raise self.data


def client(*responses):
    items = iter(responses)
    return SimpleNamespace(url='http://stash/', http_retries=len(responses)-1,
                           media=SimpleNamespace(get=lambda *a, **k: next(items)))


@pytest.mark.parametrize('error,field', [
    (requests.Timeout, 'timeout'), (TimeoutError, 'timeout'),
    (requests.exceptions.ChunkedEncodingError, 'interrupted'),
    (requests.ConnectionError, 'interrupted'), (requests.exceptions.SSLError, 'tls_failure'),
    (requests.HTTPError, 'http_failure'), (Cancelled, 'cancelled'),
    (ValueError, 'invalid'), (RuntimeError, 'other_failure')])
def test_one_terminal_outcome_per_failed_download(error, field):
    capture = Capture(Probe())
    with capture.recording('test'), pipeline_scope(True):
        pipeline_count('media_read_PRIVATE')
        with pytest.raises(error):
            bounded_media(client(Broken(error('PRIVATE'))), 'http://stash/sprite?token=PRIVATE', 128, 5.)
    counts = capture.inference_profile['counts']
    assert {k:v for k,v in counts.items() if k.startswith('media_read_')} == {'media_read_'+field:1}
    assert counts['media_http_requests'] == 1
    assert 'PRIVATE' not in json.dumps(capture.inference_profile)


def test_partial_download_is_discarded_and_retry_is_distinct_from_terminal_failure():
    capture = Capture(Probe())
    source = client(Broken(requests.exceptions.ChunkedEncodingError()), Response(b'complete'))
    with capture.recording('test'), pipeline_scope(True):
        assert bounded_media(source, 'http://stash/sprite', 128, 5.) == b'complete'
    counts = capture.inference_profile['counts']
    assert counts['media_downloaded_bytes'] == 8
    assert counts['media_http_requests'] == 2
    assert counts['media_read_retries'] == counts['media_read_recovered'] == 1
    assert 'media_read_interrupted' not in counts


def test_exhausted_retry_has_one_final_result_even_if_two_attempts_fail():
    capture = Capture(Probe())
    source = client(Broken(requests.ConnectionError()), Broken(requests.ConnectionError()))
    with capture.recording('test'), pipeline_scope(True):
        with pytest.raises(requests.ConnectionError):
            bounded_media(source, 'http://stash/sprite', 128, 5.)
    counts = capture.inference_profile['counts']
    assert counts['media_http_requests'] == 2
    assert counts['media_read_retries'] == counts['media_read_interrupted'] == 1
    assert 'media_read_recovered' not in counts
