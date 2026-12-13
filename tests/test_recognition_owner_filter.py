import json

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.hybrid_references import _query
from stash_ai.recognition.models import namespace
from stash_ai.recognition.reference_roles import owner_filter
from tests.test_recognition_hybrid_merge import prepared


def test_owner_filter_preserves_aliases_and_explicit_observations():
    alias = "owner's id"
    assert owner_filter(iter([alias])) == ('m.person = ?', alias)
    for owners, explicit in [([], False), ([alias, 'b'], False), ([alias], True)]:
        statement, parameter = owner_filter(owners, by_observation=explicit)
        assert 'json_each(?)' in statement
        assert json.loads(parameter) == owners


def test_hybrid_singleton_preserves_order_filters_and_id_replay(tmp_path):
    config, owners = prepared(tmp_path)
    with FaceDatabase(config.database) as store:
        db = store.connection
        def read(keys, ids=None):
            sql, params = _query(db, config, 'scope', namespace(config), keys, ids)
            return [dict(row) for row in db.execute(sql, params)]

        one = read(owners[:1])
        assert len(one) == 3
        assert one == [row for row in read(owners) if row['owner'] == owners[0]]
        assert read(owners[:1], [one[-1]['id']]) == one[-1:]
        assert read(owners[1:], [one[-1]['id']]) == []
        assert read([]) == []
        db.execute("UPDATE observations SET rejected='rejected' WHERE id=?", (one[0]['id'],))
        assert read(owners[:1]) == one[1:]
