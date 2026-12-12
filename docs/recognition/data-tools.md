# SQLite backups and YAML impact estimates

## Copy or restore a database

Use an existing parent directory and a fresh destination filename for each command.
Replace the examples with the actual paths used by your installation.

```powershell
python stash_ai.py database backup recognition faces.db faces-copy.db
python stash_ai.py database backup tagging tags.db tags-copy.db
python stash_ai.py database restore recognition faces-copy.db restored-faces.db
python stash_ai.py database restore tagging tags-copy.db restored-tags.db
```

Each operation captures one committed SQLite snapshot including its WAL, installation
identity and any pending records. Each copy is independent. Pause writes across both
databases if they need to represent the same point in time. Keep copies private.
These commands require a current schema and leave existing destinations and their
journal files alone. They check the database type and layout, SQLite integrity and
foreign keys before making the result available. Allow room for one full copy.

Restore writes a separate verified database. Stop active jobs before pointing
the application at the restored file. Check for pending work and changes already
published in Stash since the backup. Restoring local state does not undo remote
changes. Model weights, YAML and external media require separate backups.

## Compare two recognition configurations

```powershell
python stash_ai.py recognition check-config --face-config A.yml --compare-config B.yml --faces-db faces.db --json
```

A selects the current namespace and database. Optionally add `--scope SCOPE`.
The read-only report compares B against retained heads and checks body coverage
against B's collection contracts. Changing only a portrait weight can require
portrait work without rescanning a scene. A changed detector can require all
downstream stages. Counts overlap. The JSON includes up to 50 affected examples
and flags incomplete heads as unknown.

The estimate assumes unchanged media and selection. `source_verified` is false
because this offline check never fetches a VTT or sprite. Another compatible
historical scan can reduce actual work. Cross-scene matches can affect additional
identities. A missing database or an empty selection has a separate status.
