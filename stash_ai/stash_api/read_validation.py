"""Identity checks shared by GraphQL catalog and relationship reads."""


def record_id(row, kind):
    identifier = row.get('id') if isinstance(row, dict) else None
    if not (isinstance(identifier, str) and identifier.isascii() and identifier.isdecimal()
            and not identifier.startswith('0')):
        raise ValueError(f'Invalid {kind} ID returned by Stash.')
    return identifier


def page_ids(rows, previous, kind):
    """Validate a whole page before exposing any row or advancing the cursor."""
    if not isinstance(rows, list):
        raise ValueError(f'Invalid {kind} page returned by Stash.')
    current = set()
    for row in rows:
        identifier = record_id(row, kind)
        if identifier in current or identifier in previous:
            raise ValueError(f'Duplicate {kind} ID {identifier} in Stash results. Retry the scan.')
        current.add(identifier)
    return current


def _tags(tags):
    page_ids(tags, (), 'scene tag')
    if any(not isinstance(tag.get('name'), str) for tag in tags):
        raise ValueError('Missing scene tag name returned by Stash.')


def scene_relations(scene, fields):
    """Only enforce the requested relationships, leaving media-only reads alone."""
    if 'tags' in fields:
        _tags(scene.get('tags'))
    if 'scene_markers' in fields:
        markers = scene.get('scene_markers')
        page_ids(markers, (), 'scene marker')
        for marker in markers:
            _tags([marker.get('primary_tag')])
            _tags(marker.get('tags'))
            if not {'title', 'seconds', 'end_seconds'} <= marker.keys():
                raise ValueError('Incomplete marker returned by Stash.')
