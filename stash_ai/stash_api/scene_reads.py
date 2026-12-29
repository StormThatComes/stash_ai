"""Coordinate SQL snapshots, GraphQL media fields and one-way read fallback."""
from itertools import batched
from typing import Iterator

from stash_ai.stash_api.read_validation import page_ids, record_id, scene_relations
from stash_ai.stash_api.sql import SceneReader
from stash_ai.stash_api.transport import safe_error


class MissingSceneError(RuntimeError):
    """A successful Stash read confirmed that the requested scene is absent."""


class SceneReads:
    """Own one client's read strategy; failures disable SQL until reconfigured."""
    def __init__(self, client):
        self.client = client
        self.reader, self.report, self.merge_only = None, None, False

    def _fallback(self, exc, operation):
        self.reader = None
        if self.report is not None:
            self.report.counts['merge_graphql_fallback'] += 1
            self.report.detail(operation + '; using GraphQL: ' + safe_error(exc, self.client.api_key))
            from stash_ai.runtime.console import status
            status(self.report, read_mode='GraphQL', fallback=type(exc).__name__)
            self.report.write('Read strategy: SQL -> GraphQL (' + type(exc).__name__ + ').')

    def configure(self, report, *, merge_only=False):
        self.report, self.merge_only = report, merge_only
        try:
            reader = SceneReader(self.client, self.client.create_markers, report)
            reader.read([])
            self.reader = reader
            report.counts['merge_sql_enabled'] += 1
            from stash_ai.runtime.console import status
            status(report, read_mode='SQL')
        except Exception as exc:
            self._fallback(exc, 'Merge SQL unavailable')

    def _sql_read(self, method, *args):
        if self.reader is None:
            return None
        try:
            return getattr(self.reader, method)(*args)
        except Exception as exc:
            self._fallback(exc, 'Merge SQL ' + method + ' failed')
            return None

    def snapshots(self, ids):
        return self._sql_read('read', ids)

    def page(self, after, size):
        return self._sql_read('page', after, size)

    def _page_completed(self):
        if self.report is not None:
            self.report.counts['source_pages'] += 1
            from stash_ai.runtime.console import status
            status(self.report, pages=self.report.counts['source_pages'])

    def find_for_merge(self, scene_id):
        scenes = self.snapshots([scene_id])
        if scenes is None:
            return self.find(scene_id)
        scene = scenes.get(str(int(scene_id)))
        if scene is None:
            raise MissingSceneError(f'Scene {scene_id} no longer exists.')
        return scene

    def iter_scenes(self, ids: list[str] | None = None) -> Iterator[dict]:
        if ids:
            for group in batched(dict.fromkeys(ids), min(self.client.scene_page_size, 1000)):
                snapshots = (self.snapshots(group)
                             if self.merge_only else None)
                if snapshots is not None:
                    self._page_completed()
                for scene_id in group:
                    try:
                        if snapshots is None:
                            scene = self.find(scene_id)
                        else:
                            scene = snapshots.get(str(int(scene_id)))
                            if scene is None:
                                raise MissingSceneError(f'Scene {scene_id} no longer exists.')
                    except Exception as exc:
                        if self.report is None:
                            raise
                        self.report.unread_scenes[str(scene_id)] = exc
                        continue
                    yield scene
            return
        after = 0
        if self.merge_only and self.reader:
            while True:
                scenes = self.page(after, min(self.client.scene_page_size, 1000))
                if scenes is None:
                    break
                self._page_completed()
                yield from scenes.values()
                if len(scenes) < min(self.client.scene_page_size, 1000):
                    return
                after = max(map(int, scenes))
        page, seen = 1, set()
        while True:
            reader = self.reader
            fields = 'id title paths { sprite vtt }' if reader else self.client.scene_fields()
            result = self.client.gql('''query StashAIScenes($filter: FindFilterType!) {
                findScenes(filter: $filter) {
                    scenes { ''' + fields + ''' }
                }
            }''', {"filter": {"page": page, "per_page": self.client.scene_page_size,
                              "sort": "id", "direction": "ASC"}})["findScenes"]["scenes"]
            seen.update(page_ids(result, seen, 'scene'))
            for scene in result:
                scene_relations(scene, fields)
            self._page_completed()
            if reader and result:
                snapshots = self.snapshots([scene['id'] for scene in result])
                for scene in result:
                    if snapshots is None:
                        yield self.find(scene['id'])
                    elif scene['id'] in snapshots:
                        yield {**scene, **snapshots[scene['id']]}
                    # A scene removed between the two read requests is skipped.
            else:
                yield from (scene for scene in result if not after or int(scene['id']) > after)
            if len(result) < self.client.scene_page_size:
                return
            page += 1

    def find(self, scene_id: str) -> dict:
        reader = self.reader
        if reader and self.merge_only:
            return self.find_for_merge(scene_id)
        fields = 'id title paths { sprite vtt }' if reader else self.client.scene_fields()
        data = self.client.gql("""query StashAIScene($id: ID!) {
            findScene(id: $id) {
                """ + fields + """
            }
        }""", {"id": scene_id})["findScene"]
        if data is None:
            raise MissingSceneError(f"Scene {scene_id} no longer exists.")
        received = record_id(data, 'scene')
        if received != str(scene_id) and not (str(scene_id).isdecimal() and int(received) == int(scene_id)):
            raise ValueError(f'Stash returned scene {received!r} for requested scene {scene_id}.')
        scene_relations(data, fields)
        if reader:
            scenes = self.snapshots([data['id']])
            if scenes is None:
                return self.find(scene_id)
            if data['id'] not in scenes:
                raise MissingSceneError(f'Scene {scene_id} no longer exists.')
            data.update(scenes[data['id']])
        return data
