"""Partial Stash reads must never authorize retirement, reparenting or deletion."""
from types import SimpleNamespace

import pytest

from stash_ai.cleanup.client import CleanupClient
from stash_ai.cleanup.prune import PruneClient, prune_tags
from stash_ai.domain import TagHierarchy, DEFAULT_HIERARCHY_DESCRIPTION
from stash_ai.evidence.labels import AI
from stash_ai.publication import groups
from stash_ai.stash_api.client import StashClient
from stash_ai.stash_api.scene_reads import SceneReads, MissingSceneError
from stash_ai.stash_api.tags import TagResolver
from tests.helpers.prune import PruneStash
from tests.helpers.stash import Stash


def client(gql):
    stash = object.__new__(StashClient)
    stash.scene_page_size = 2
    stash.create_markers = True
    stash.gql = gql
    return stash


@pytest.mark.parametrize('bad', [{}, [], False, '', 0, {'id': '2'}])
def test_bad_scene_read_cannot_retire_a_pending_scene(bad):
    reads = SceneReads(client(lambda *_: {'findScene': bad}))
    reads.report = SimpleNamespace(unread_scenes={})
    assert list(reads.iter_scenes(['1'])) == []
    assert isinstance(reads.report.unread_scenes['1'], ValueError)
    reads.client.gql = lambda *_: {'findScene': None}
    with pytest.raises(MissingSceneError):
        reads.find('1')


@pytest.mark.parametrize('bad', [{}, [], False, {'id': '2', 'name': 'other'}])
def test_bad_tag_read_is_not_an_optional_miss(bad):
    stash = client(lambda *_: {'findTag': bad})
    with pytest.raises(ValueError):
        stash.find_tag_by_id('1', required=False)
    stash.gql = lambda *_: {'findTag': None}
    assert stash.find_tag_by_id('1', required=False) is None


@pytest.mark.parametrize('group', [False, True])
@pytest.mark.parametrize('change', ['id', 'name', 'parents', 'parent_id'])
def test_refresh_never_overwrites_renamed_or_incomplete_tag(group, change):
    stash = Stash()
    if group:
        stash.tag(groups.ROOT)
        tag = stash.tag(groups.group_name('core'))
        tag.update(description=groups.group_description('core'))
        resolver = TagResolver(stash, source=AI)
        resolve, name = groups.for_resolver(None, resolver).resolve, 'core'
    else:
        stash.tag('ai:group:skating')['description'] = DEFAULT_HIERARCHY_DESCRIPTION
        tag = stash.tag('ai:core')
        hierarchy = TagHierarchy({'core': ('ai:group:skating',)}, {'ai:group:skating': ()}, 'ai:group:')
        resolver = TagResolver(stash, hierarchy, source=AI)
        resolve, name = resolver.resolve, tag['name']
    resolver.preload()
    if change == 'id':
        tag['id'] = '8'
        stash.find_tag_by_id = lambda _: tag
    elif change == 'name':
        tag['name'] = 'manual'
    elif change == 'parents':
        tag.pop('parents')
    else:
        tag['parents'] = [dict(id='0', name='bad')]
    with pytest.raises(ValueError):
        resolve(name)
    assert not stash.writes


@pytest.mark.parametrize('operation', ['scenes', 'tags', 'cleanup', 'prune'])
def test_repeated_full_page_stops_without_a_third_request(operation):
    calls = []
    pruning = PruneStash()
    template = pruning.tag(pruning.add('op:empty'))

    def gql(query, variables=None):
        if 'PruneCapabilities' in query:
            return PruneStash().gql(query, variables)
        page = variables['filter']
        calls.append(page['page'])
        assert len(calls) <= 2
        records = [dict(template, id=str(i+1), name='tag-' + str(i+1)) for i in range(page['per_page'])]
        if operation == 'scenes':
            return {'findScenes': {'scenes': [dict(row, tags=[], scene_markers=[]) for row in records]}}
        return {'findTags': {'tags': records, 'count': len(records)}}

    stash = client(gql)
    with pytest.raises(ValueError, match='[Dd]uplicate'):
        if operation == 'scenes':
            list(SceneReads(stash).iter_scenes())
        elif operation == 'tags':
            list(stash.iter_tags())
        elif operation == 'cleanup':
            CleanupClient(stash).catalog()
        else:
            PruneClient(stash).catalog()
    assert calls == [1, 2]


@pytest.mark.parametrize('second', ['1', '01', '-1', 1, None])
def test_invalid_or_duplicate_scene_id_rejected_before_yielding_page(second):
    reads = SceneReads(client(lambda *_: {'findScenes': {'scenes': [{'id': '1'}, {'id': second}]}}))
    with pytest.raises(ValueError):
        next(reads.iter_scenes())


@pytest.mark.parametrize('bad', ['parent', 'duplicate'])
def test_pruning_rejects_partial_relationships_or_duplicate_candidates_before_write(bad):
    stash = PruneStash()
    identifier = stash.add('op:empty')
    gql = stash.gql

    def incomplete(query, variables=None):
        if 'PruneCandidates' in query:
            rows = [stash.tag(identifier)]
            if bad == 'duplicate':
                rows *= 2
            else:
                rows[0]['parents'] = [{}]
            return {'findTags': {'tags': rows}}
        return gql(query, variables)

    stash.gql = incomplete
    with pytest.raises(ValueError):
        prune_tags(stash, ['op:'], report=lambda _: None, candidate_ids=[identifier])
    assert not stash.deleted


def test_dry_run_does_not_prune_parent_when_child_count_exceeds_visible_relationships():
    stash = PruneStash(dry=True)
    root = stash.add('ai:root')
    stash.add('ai:leaf', [root])
    original = stash.tag

    def incomplete(identifier):
        item = original(identifier)
        if identifier == root:
            item['child_count'] = 2
        return item

    stash.tag = incomplete
    stats = prune_tags(stash, report=lambda _: None)
    assert stats['tags_pruned'] == 1
    assert not stash.deleted


def test_pruning_a_wide_branch_reads_each_child_link_a_bounded_number_of_times():
    class Child(dict):
        reads = 0

        def __getitem__(self, key):
            Child.reads += 1
            return super().__getitem__(key)

    stash = PruneStash(dry=True)
    root = stash.add('ai:root')
    for i in range(100):
        stash.add('ai:leaf-' + str(i), [root])
    original = stash.tag

    def measured(identifier):
        item = original(identifier)
        item['children'] = [Child(child) for child in item['children']]
        return item

    stash.tag = measured
    assert prune_tags(stash, report=lambda _: None)['tags_pruned'] == 101
    assert Child.reads < 1000


@pytest.mark.parametrize('bad', [
    {'id': '1'},
    {'id': '1', 'tags': []},
    {'id': '1', 'tags': [{'id': '3'}], 'scene_markers': []},
    {'id': '1', 'tags': [], 'scene_markers': [{'id': '2', 'primary_tag': {'id': '3', 'name': 'manual'}}]},
    {'id': '1', 'tags': [], 'scene_markers': [{'id': '2', 'tags': []}]},
])
def test_incomplete_graphql_relationships_cannot_replace_manual_tags_or_duplicate_markers(bad):
    reads = SceneReads(client(lambda *_: {'findScene': bad, 'findScenes': {'scenes': [bad]}}))
    with pytest.raises(ValueError):
        reads.find('1')
    with pytest.raises(ValueError):
        next(reads.iter_scenes())


def test_tag_only_graphql_read_requires_no_marker_list():
    scene = {'id': '1', 'tags': [{'id': '9', 'name': 'manual'}]}
    stash = client(lambda *_: {'findScene': scene})
    stash.create_markers = False
    assert SceneReads(stash).find('1') == scene
