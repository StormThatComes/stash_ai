"""Contract digests must match the existing persisted JSON wire representation."""
import hashlib
import json
from types import MappingProxyType

import pytest

from stash_ai.recognition import config


def old_digest(value):
    wire = json.dumps(config.plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(wire.encode()).hexdigest()


def test_contract_digest_preserves_frozen_and_plain_payloads():
    data = config.defaults()
    frozen = config._freeze(data)
    for value in (data, frozen, [frozen, {1: 'ść', 2: -0.0}, (False, None, 1.25e-25)],
                  MappingProxyType({'z': (), 'a': [frozen, frozen]})):
        assert config.digest(value) == old_digest(value)
    assert config.digest(data) == config.digest(frozen)
    data['detection']['min_face_pixels'] += 1
    assert config.digest(data) != config.digest(frozen)


def test_contract_digest_does_not_materialize_a_second_object_tree(monkeypatch):
    def unexpected(_value):
        pytest.fail('copied the entire signature payload before JSON encoding')

    settings = {'plain': config.defaults(), 'nested': (config._freeze(config.defaults()),)}
    reference = old_digest(settings)
    monkeypatch.setattr(config, 'plain', unexpected)
    assert config.digest(settings) == reference


@pytest.mark.parametrize('bad,problem', [(float('nan'), ValueError), (float('inf'), ValueError),
                                         (b'raw', TypeError), (object(), TypeError)])
def test_digest_rejects_non_json_values_inside_proxies(bad, problem):
    value = MappingProxyType({'nested': (MappingProxyType({'key': bad}),)})
    with pytest.raises(problem):
        config.digest(value)
