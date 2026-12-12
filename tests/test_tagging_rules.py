"""Per-scene publication and per-label qualification boundaries."""
from types import SimpleNamespace
import pytest

from stash_ai.models import ModelSettings, SOURCES
from stash_ai.evidence.temporal.policy import TemporalPolicy
from tests.helpers.evidence import frames, paired_records



def test_reject_wrong_scene():
    from stash_ai.stash_api.scene_reads import SceneReads
    client = SimpleNamespace(scene_page_size=100, scene_fields=lambda: 'id', gql=lambda *args: {'findScene': {'id': '2'}})
    reads = SceneReads(client)
    with pytest.raises(ValueError, match='requested scene 1'):
        reads.find('1')
    with pytest.raises(ValueError):
        list(reads.iter_scenes(['1']))


def test_duplicate_vocabulary(tmp_path):
    from stash_ai.backends.vocabulary import load_vocabulary
    (tmp_path / 'selected_tags.csv').write_text('name,name,category\nwrong,actual,0\n')
    config = ModelSettings(SOURCES['wd'], tmp_path, 0.4, 0.4, 4, download_missing=False)
    with pytest.raises(ValueError, match='Duplicate'):
        load_vocabulary(config)


def test_joytag_invalid_config(tmp_path):
    from stash_ai.reports.model_assets import build_report
    from tests.test_model_asset_health import settings
    values = settings(tmp_path)
    (values[0].model_dir / 'config.json').write_text('not JSON')
    report = build_report(values)
    assert report['models'][0]['healthy'] is False
    assert report['models'][0]['metadata'].startswith('invalid')


@pytest.mark.parametrize('field', ['reasons', 'details'])
def test_isolate_corrupt_history(tmp_path, field):
    from stash_ai.history.store import HistoryStore
    with HistoryStore(tmp_path / 'history.sqlite3') as store:
        store.start('run', 'scope', 'inference', '2026-10-15T00:00:00+00:00', {})
        for scene in ['1', '2']:
            store.record_decision('run', 'scope', scene, 'wd', 'infer', 'finished', [], {})
        store.flush()
        store.connection.execute('UPDATE reuse_decisions SET ' + field + "='{' WHERE scene='2'")
        store.connection.commit()
        corruption = dict(count=0, examples=[])
        assert [d['scene'] for d in store.decisions('scope', corruption=corruption)] == ['1']
        assert corruption['count'] == 1


def test_overrides_affect_one_marker_and_recompute_scene_stats():
    from stash_ai.evidence.temporal.markers import build_markers
    from stash_ai.evidence.cache_views import views
    from stash_ai.runtime.settings import RuntimeSettings
    policy = TemporalPolicy(label_thresholds={'wd': {'marker': {'core': .95}, 'scene': {'core': .6}}})
    policy.validate()
    app = RuntimeSettings(TEMPORAL_POLICY=policy)
    rows = frames([[('core', .9), ('keep', .9)]] * 3)
    markers, _ = build_markers(app, rows, (), threshold=.8, source='wd')
    assert [m.tag for m in markers] == ['keep']
    scenes, _ = paired_records({'wd': [.65, .65]})
    projected = views(app, scenes)[1]['wd']
    assert projected['items'][0]['statistics'] != scenes['wd']['items'][0]['statistics']
    scenes['wd']['meta']['scene_score_floor'] = .6
    with pytest.raises(ValueError, match='floor'):
        views(app, scenes)


def test_overrides_only_affect_the_target_scene():
    from stash_ai.publication.overrides import scene_rules
    from stash_ai.publication.planning.merged_evidence import prepare_sync_evidence
    from stash_ai.runtime.settings import RuntimeSettings
    app = RuntimeSettings(CREATE_MARKERS=False, SCENE_OVERRIDES=scene_rules({
        '1': {'mute_tags': ['core'], 'protect_marker_ids': ['123']}}))
    for scene, labels in [('1', set()), ('2', {'core'})]:
        evidence = prepare_sync_evidence(app, None, None, dict(id=scene), [dict(tag='core')], [],
                                         cleanup=False, report=None)
        assert evidence.scene_labels == labels


def test_protected_marker_blocks_update_delete_and_duplicate(monkeypatch):
    from stash_ai.publication.planning import merged_markers
    from stash_ai.publication.planning.types import MergeSyncPlan
    from stash_ai.runtime.settings import RuntimeSettings
    app = RuntimeSettings(SCENE_OVERRIDES={'1': {'protect_marker_ids': ['123']}})
    existing = dict(id='123', seconds=1., end_seconds=2., primary_tag=dict(id='4', name='ai:core'))
    resolved = SimpleNamespace(scene=dict(id='1', scene_markers=[existing]), markers=[], blocked_names={'ai:core'})
    monkeypatch.setattr(merged_markers, '_wanted_markers', lambda *args: [
        (dict(primary_tag_id='4'), dict(seconds=1., end_seconds=2.))])
    plan = MergeSyncPlan({}, set(), set(), set())
    merged_markers.plan_markers(app, None, resolved, None, plan, report=None)
    assert not plan.deletes and not plan.updates and not plan.creates


def test_cache_report_lists_only_scenes_below_label_coverage(tmp_path, monkeypatch):
    from tests.test_cache_report import app, issue, pair, report, seed
    policy = TemporalPolicy(label_thresholds={'wd': {'scene': {'common': .2}, 'marker': {'common': .3}}})
    monkeypatch.setattr(app, 'TEMPORAL_POLICY', policy)
    path = tmp_path / 'state.sqlite3'
    for scene, scene_floor, marker_floor in [('1', .25, .6), ('2', .1, .2)]:
        outputs = pair()
        outputs['scene']['meta']['scene_score_floor'] = scene_floor
        outputs['markers']['meta']['marker_score_floor'] = marker_floor
        seed(path, scene=scene, outputs=outputs)
    data = report(path)
    assert data['label_thresholds'] == policy.label_thresholds
    assert data['totals']['fully_ready_scenes'] == 1
    assert data['totals']['inference_pairs'] == 1
    result = issue(data, '1')['outputs']
    assert result['scene']['required_floor'] == pytest.approx(.17)
    assert result['markers']['required_floor'] == pytest.approx(.255)
