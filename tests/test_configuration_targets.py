"""One command uses the same captured bytes, target paths and worker settings."""
import hashlib

import pytest

from stash_ai.commands.arguments import parse_args
from stash_ai.config import load_model_configuration, load_model_settings
from stash_ai.publication.overrides import scene_rules
from stash_ai.runtime.configuration import EffectiveConfiguration, read_bytes, is_file
from stash_ai.runtime.context import RuntimeContext


def configuration(directory, protected):
    directory.mkdir()
    path = directory / 'tagger.yml'
    path.write_text(f'version: 1\nmerge_workers: 3\nscene_overrides:\n  "1":\n'
                    f'    protect_marker_ids: ["{protected}"]\n')
    return path


@pytest.mark.parametrize('replace', [False, True])
def test_config_symlink_target_and_protections_are_captured_once(tmp_path, monkeypatch, replace):
    monkeypatch.delenv('WD_MODEL_PATH', raising=False)
    first, second = configuration(tmp_path / 'old', 7), configuration(tmp_path / 'new', 8)
    link = tmp_path / 'active.yml'
    try:
        link.symlink_to(first)
    except OSError as error:
        pytest.skip(f'Cannot create a test symlink on this platform: {error}')
    runtime = RuntimeContext()
    args = parse_args(runtime, ['--sync-marker-groups-only', '--model-config', str(link)])
    link.unlink()
    if replace:
        link.symlink_to(second)
    with args.configuration_snapshot.use():
        data = load_model_configuration(args.model_config, assets_only=True)
        assert scene_rules(data['scene_overrides'])['1']['protect_marker_ids'] == ['7']
        assert is_file(link)
        assert hashlib.sha256(read_bytes(link)).hexdigest() == args.configuration_snapshot.hashes['model_config']
        settings = load_model_settings(link, ['wd'], None, offline=True, assets_only=True)
        assert settings[0].model_dir == first.resolve().parent / 'models' / 'wd'
    assert is_file(link) is replace
    if replace:
        assert read_bytes(link) == second.read_bytes()


def test_worker_default_survives_file_removal_after_capture(tmp_path, monkeypatch):
    path = configuration(tmp_path / 'models', 7)
    capture = EffectiveConfiguration.capture

    def snapshot(args):
        result = capture(args)
        path.unlink()
        return result

    monkeypatch.setattr(EffectiveConfiguration, 'capture', staticmethod(snapshot))
    args = parse_args(RuntimeContext(), ['--merge-only', '--model-config', str(path)])
    assert args.merge_workers == 3
