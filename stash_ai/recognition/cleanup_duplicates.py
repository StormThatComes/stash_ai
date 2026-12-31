"""Validate cross-installation cleanup, including exact duplicate evidence."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from urllib.parse import parse_qs, urlsplit

from stash_ai.stash_api.transport import absolute_stash_url
from .portraits import image_digest
from .progress import tracking
from .publication import PendingRecognition, generated_name, operation_id, unverified_readd
from .publication_queue import current
from .stash import PROFILE_ATTRIBUTES, check_installation_token, checked_id


@dataclass(frozen=True)
class Keeper:
    performer: str
    token: str
    namespace: str
    person: str
    digest: str


@dataclass(frozen=True)
class ForeignProfile:
    source: str
    token: str
    scenes: frozenset[str]
    data_version: int
    updated_at: str
    image_path: str | None
    keeper: Keeper | None = None

    @property
    def reason(self):
        return 'retired_installation_duplicate' if self.keeper else 'outside_current_installation'

    def evidence(self):
        proof = dict(scenes=sorted(self.scenes, key=int), updated_at=self.updated_at)
        if self.keeper:
            proof.update(keeper=self.keeper.performer, keeper_token=self.keeper.token,
                         portrait_sha256=self.keeper.digest)
        return proof

    def description(self, result=None):
        action = f'{self.source} {result}' if result else f'would delete {self.source}'
        owner = self.token.split(':')[1]
        count = '1 scene' if len(self.scenes) == 1 else f'{len(self.scenes)} scenes'
        if self.keeper:
            keep = 'kept' if result else 'keep'
            return (f'Exact duplicate: {action}, {keep} {self.keeper.performer} '
                    f'({count}, identical portrait, installation {owner})')
        return f'Other installation: {action} ({count}, installation {owner})'


def _keepers(database, scope, bound):
    """Index acknowledged images once, without downloading the active catalogue."""
    result = defaultdict(list)
    installation = database.installation
    for row in database.connection.execute("""
        SELECT p.id,p.performer,p.token,p.namespace,i.payload,i.precondition
        FROM publications i JOIN people p ON p.id=i.person AND p.scope=i.scope
        WHERE i.scope=? AND i.kind='image' AND i.scene='' AND i.target=p.performer
          AND i.status IN ('confirmed','observed')
          AND NOT EXISTS (SELECT 1 FROM identity_merges m WHERE m.source=p.id)
        """, (scope,)):
        check_installation_token(installation, row['id'], row['token'])
        digest = json.loads(row['payload']).get('sha256')
        if (bound[row['performer']] == 1 and json.loads(row['precondition']).get('token') == row['token']
                and isinstance(digest, str) and re.fullmatch('[a-f0-9]{64}', digest)
                and digest != hashlib.sha256(b'').hexdigest()):
            result[digest].append(Keeper(row['performer'], row['token'], row['namespace'], row['id'], digest))
    return result


def _managed(db, scope, keeper, scenes):
    """Stale profiles and links introduced outside recognition cannot authorize deletion."""
    def entry(scene, kind):
        return db.execute('SELECT status,target,payload FROM publications WHERE id=?',
                          (operation_id(scope, scene, keeper.person, kind),)).fetchone()

    for scene in scenes:
        if current(db, scope, keeper.namespace, scene) is not None:
            return False
        link, removal = entry(scene, 'link'), entry(scene, 'unlink')
        if (not link or link['target'] != keeper.performer or link['status'] not in ('confirmed', 'observed')
                or removal and removal['status'] in ('pending', 'unknown')):
            return False
        payload = json.loads(link['payload'])
        if (payload.get('performer') != keeper.performer
                or payload.get('active') is not True or payload.get('managed') is not True
                or unverified_readd(payload, keeper.performer, removal)):
            return False
    return True


def _plain_source(row, token):
    return (row.get('details') == token and row.get('name') == generated_name(token.split(':')[2])
            and all(row.get(field) is False for field in ('favorite', 'ignore_auto_tag'))
            and 'urls' in row and row['urls'] in (None, [])
            and all(row.get(field) == [] for field in ('alias_list', 'tags', 'stash_ids'))
            and row.get('custom_fields') == {}
            and all(type(row.get(field)) is int and row[field] == 0
                    for field in ('image_count', 'gallery_count'))
            and all(field in row and row[field] in (None, '') for field in PROFILE_ATTRIBUTES))


def _scenes(row):
    rows, size = row.get('scenes'), row.get('scene_count')
    if not isinstance(rows, list) or type(size) is not int or len(rows) != size:
        raise ValueError('Incomplete Stash performer scene inventory.')
    scenes = frozenset(checked_id(item)['id'] for item in rows)
    if len(scenes) != size:
        raise ValueError('Stash repeated a scene in a performer inventory.')
    return scenes


def _portrait(client, config, row):
    # A default avatar or the same URL copied onto two profiles proves nothing.
    path = row.get('image_path')
    if not path:
        return None
    parts = urlsplit(absolute_stash_url(path, client.url))
    expected = urlsplit(client.url).path.rstrip('/') + '/performer/' + row['id'] + '/image'
    if parts.path != expected or 'default' in parse_qs(parts.query, keep_blank_values=True):
        return None
    return image_digest(client, row, row['id'], config)


def _pair(client, source, token, keeper):
    old, live = client.cleanup_pair(source, keeper.performer)
    checked_id(old, source)
    checked_id(live, keeper.performer)
    if (not _plain_source(old, token) or live.get('details') != keeper.token
            or not old.get('updated_at') or not live.get('updated_at')):
        return None
    scenes = _scenes(old)
    if not scenes or scenes != _scenes(live):
        return None
    return old, live, scenes


def plan(database, client, config, scope, sources, occurrences, bound, counts, report, *,
         keep_current, version):
    """Only explicit reset mode can skip the unique keeper and portrait checks."""
    db = database.connection
    by_digest = {} if keep_current else _keepers(database, scope, bound)

    def protect(performer, reason):
        counts[reason] += 1
        counts['protected_foreign_or_mixed'] += 1
        report.optional('recognition_duplicate', report.detail, f'Protected performer {performer} ({reason})')

    result = []
    with tracking(sources, 'Verify other recognition installations', unit='performer') as tracked:
        for row, token in tracked:
            source = row['id']
            if (occurrences[token] != 1 or row.get('details') != token
                    or row.get('name') != generated_name(token.split(':')[2])):
                protect(row['id'], 'protected_edited_or_ambiguous')
                continue
            if keep_current:
                old = checked_id(client.cleanup_profile(source), source)
                if (not _plain_source(old, token) or not old.get('updated_at')
                        or old.get('image_path') != row.get('image_path')):
                    protect(source, 'protected_metadata_or_edits')
                    continue
                proof = ForeignProfile(source, token, _scenes(old), version, old['updated_at'], old.get('image_path'))
                result.append((source, frozenset({token}), proof))
                continue
            matches = by_digest.get(_portrait(client, config, row), ()) if by_digest else ()
            if len(matches) != 1 or occurrences[matches[0].token] != 1:
                protect(row['id'], 'no_unique_published_portrait')
                continue
            keeper = matches[0]
            pair = _pair(client, source, token, keeper)
            if not pair:
                protect(row['id'], 'protected_metadata_or_scenes')
                continue
            old, live, scenes = pair
            if (old.get('image_path') != row.get('image_path') or _portrait(client, config, live) != keeper.digest
                    or not _managed(db, scope, keeper, scenes)):
                protect(row['id'], 'protected_unverified_keeper')
                continue
            proof = ForeignProfile(source, token, scenes, version, old['updated_at'], old['image_path'], keeper)
            result.append((source, frozenset({token}), proof))
    counts['outside_current' if keep_current else 'duplicates'] = len(result)
    return result


def recheck(database, client, config, scope, proof):
    """Run inside before_dispatch, after the delete intent has been committed."""
    db, keeper = database.connection, proof.keeper
    identities = [(proof.token, proof.source)]
    if keeper:
        identities.append((keeper.token, keeper.performer))
    for token, expected in identities:
        hits = client.find_token(token)
        if len(hits) != 1 or checked_id(hits[0])['id'] != expected:
            raise PendingRecognition('Recognition cleanup ownership is no longer unique.')
    if keeper is None:
        old = checked_id(client.cleanup_profile(proof.source), proof.source)
        if (not _plain_source(old, proof.token) or _scenes(old) != proof.scenes
                or old.get('updated_at') != proof.updated_at or old.get('image_path') != proof.image_path
                or db.execute('PRAGMA data_version').fetchone()[0] != proof.data_version):
            raise PendingRecognition('Other installation profile or local database changed before deletion.')
        return
    pair = _pair(client, proof.source, proof.token, keeper)
    if (not pair or pair[2] != proof.scenes or pair[0]['updated_at'] != proof.updated_at
            or pair[0]['image_path'] != proof.image_path or not _managed(db, scope, keeper, proof.scenes)):
        raise PendingRecognition('Duplicate cleanup profile or scene evidence changed.')
    for row in pair[:2]:
        if _portrait(client, config, row) != keeper.digest:
            raise PendingRecognition('Duplicate cleanup portrait changed.')
    # The image downloads can race with profile edits. Read the pair again.
    final = _pair(client, proof.source, proof.token, keeper)
    if (not final or final[2] != proof.scenes
            or any((a['updated_at'], a['image_path']) != (b['updated_at'], b['image_path'])
                   for a, b in zip(pair[:2], final[:2]))
            or db.execute('PRAGMA data_version').fetchone()[0] != proof.data_version):
        raise PendingRecognition('Duplicate cleanup evidence changed before deletion.')
