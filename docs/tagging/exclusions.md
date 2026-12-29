# Exclusions and cleanup

[Documentation index](../README.md) · [Tagging workflow](README.md)

- [Files](#files)
- [Renamed configuration and CLI options](#renamed-configuration-and-cli-options)
- [Cleanup](#cleanup)
- [Global exclusions](#global-exclusions)
- [Core-only exclusions](#core-only-exclusions)
- [Persistence and replay](#persistence-and-replay)
- [Interrupted cleanup](#interrupted-cleanup)
- [Empty tag definitions](#empty-tag-definitions)

Exclusions are applied during ordinary merge and dedicated
GPU-free cleanup modes.

## Files

`scene_tag_exclusions.yml` defines global and per-model scene-tag
rules. A global exclusion also applies to marker cores/extras
and hierarchy creation.

`marker_core_exclusions.yml` excludes primary marker tags
without globally prohibiting the label in other roles.

The code-level `MARKER_TAG_BLOCKLIST` option has been retired.
Use these YAML files. Core-only rules allow the label as
a marker extra or scene tag, while
`scene_tag_exclusions.yml` covers scenes and primary/extra
marker tags. There is no longer a separate all-marker-role
exclusion that also preserves scene-tag usage.

Cache saved with an empty blocklist remains usable.
Non-empty or unknown historical blocklists require
`--restart` for affected scene/model pairs before normal
marker merge or rethreshold. Cleanup can still retract
previously published evidence without inference, respecting
historical rules and boundaries.

## Renamed configuration and CLI options

Each setting now has one supported name:

| Legacy name | Current name |
|---|---|
| YAML `excluded_tags` | `excluded_scene_tags` |
| Automatically selected `joytag_marker_core_exclusions.yml` | `marker_core_exclusions.yml` |
| `--model` | `--models` |
| `--tag-exclusions` | `--scene-tag-exclusions` |
| `--sync-marker-core-only` | `--cleanup-markers-only` |

Rename the YAML list key without changing its values or
`by_model` section. Move your custom marker-exclusions
file to the new name, or pass it explicitly with
`--marker-core-exclusions PATH`. If both files exist,
keep your custom policy rather than overwriting it
with the application's empty default. Update scripts
and schedules. The CLI requires full option names;
retired aliases/YAML keys now fail validation.

## Cleanup

```powershell
python .\stash_ai.py --models all --cleanup-only --dry-run
python .\stash_ai.py --models all --cleanup-only
```

Partial scopes:

```powershell
python .\stash_ai.py --models all --cleanup-markers-only
python .\stash_ai.py --models all --cleanup-scene-tags-only
```

Cleanup runs neither models nor sprite downloads.

## Global exclusions

A global rule can remove forbidden `ai:/jt:/wd:/dtq:/op:`
tags from scenes and markers, and during full cleanup
may delete the tag definition itself. Stash deletes its
other relationships when that definition is removed.

This is deliberately stronger than core-only exclusion.
Before adding a global blacklist entry, make sure
the tag definition is not needed for manual use.

## Core-only exclusions

`marker_core_exclusions.yml` removes only managed markers
whose core label is forbidden. The tag definition remains,
and the label may still be used as an extra.

Manual markers are not adopted merely because their
tag names are similar.

## Persistence and replay

Raw model evidence remains in `tagger_sources.sqlite3`.
Cleanup stores compact metadata needed to read earlier
publications correctly without rewriting all raw results.

After removing an exclusion, ordinary `--merge-only` can
republish a result from retained evidence unless it was
manually lost in a way that cannot be reconstructed.

## Interrupted cleanup

Either resume interrupted cleanup with **identical rules**,
or run `--abandon-pending` before using a new policy.
Do not silently change policies while cleanup is pending.

## Empty tag definitions

Optionally:

```powershell
python .\stash_ai.py --models all --cleanup-only --prune-empty-tags
python .\stash_ai.py --prune-empty-tags-only --dry-run
```

Pruning removes only verified unused leaves and respects
managed marker groups.

## Local edits and model thresholds

In tagger_models.yml set scene_overrides keyed by quoted scene ID. The optional
mute_tags list contains raw generated scene labels. Manual links remain intact.
Use protect_marker_ids for corrected markers. They are excluded from updates
and deletes, and overlapping proposals with the same primary tag are suppressed.
Use positive IDs. Quoted marker IDs with leading zeros match their decimal IDs.
The standalone `--sync-marker-groups-only` command reads these rules from
`--model-config` (default `tagger_models.yml`) before contacting Stash. It skips
protected markers in previews and writes and reports the skipped count as
`markers_protected`. It loads no model weights or vocabularies.
Protection switches global cleanup to per-scene evaluation. Removing an override
and running --merge-only restores normal handling using retained predictions.

In temporal_policy.yml use label_thresholds keyed by model, then scene or
marker, then raw label. See both YAML files for examples. The override replaces
the default high threshold for that label. Normal inference widens retained
floors as needed. A cache below the required coverage fails closed for that
scene. Re-run inference with --restart to repopulate the affected evidence.
