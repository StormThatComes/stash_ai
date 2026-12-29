"""Prepare runtime options, policies and model assets in CLI phase order."""
from stash_ai.evidence.temporal.policy import TemporalPolicy
from stash_ai.models import SOURCES


def runtime_options(app, args):
    from stash_ai.commands.validation import mode_flags
    from stash_ai.runtime.report import RunReport
    from tqdm import tqdm
    if not hasattr(args, 'report'):
        args.report = RunReport(args.verbose, tqdm.write)
    app.DRY_RUN = app.DRY_RUN or args.dry_run
    if args.markers_only or args.cleanup_markers_only or args.sync_marker_groups_only:
        app.APPLY_SCENE_TAGS, app.CREATE_MARKERS = False, True
    elif args.scene_tags_only or args.cleanup_scene_tags_only:
        app.APPLY_SCENE_TAGS, app.CREATE_MARKERS = True, False
    elif args.cleanup_only:
        app.APPLY_SCENE_TAGS, app.CREATE_MARKERS = True, True
    hierarchy_only, cleanup_only = mode_flags(args)
    return hierarchy_only, cleanup_only


def selected_settings(app, args):
    settings = app.services.load_model_settings(args.model_config, args.models, args.device, args.offline)
    for config in settings:
        args.report.record_model(config)
    args.report.write("Selected models: " + ", ".join(f"{item.source.title} ({item.source.code})" for item in settings))
    return settings


def download_models(app, settings):
    for config in settings:
        app.services.load_vocabulary(config)
        app.services.ensure_files(config, app.services.weight_files(config))
        if config.source.key == "joytag":
            from stash_ai.backends.joytag import loader_path
            loader_path(config.download_missing)
        print(f"{config.source.title}: files ready in {config.model_dir}.")


def load_scene_overrides(app, path):
    """Use the configuration snapshot even if a YAML editor replaced the file."""
    from stash_ai.config import load_model_configuration
    from stash_ai.publication.overrides import scene_rules
    data = load_model_configuration(path.expanduser(), assets_only=True)
    app.SCENE_OVERRIDES = scene_rules(data.get('scene_overrides', {}))


def policies(app, args, *, hierarchy_only, cleanup_only):
    from stash_ai.evidence.temporal.policy import load_policy
    app.TEMPORAL_POLICY = (
        load_policy(args.temporal_policy)
        if not hierarchy_only else TemporalPolicy())
    from stash_ai.runtime.configuration import is_file
    path = getattr(args, 'model_config', None)
    if not hierarchy_only and path and is_file(path):
        load_scene_overrides(app, path)
    app.services.validate_config(scene_work=not hierarchy_only and not cleanup_only and not args.explain_tag)
    empty_policies = {name: frozenset() for name in SOURCES}
    core_policies = (
        app.services.load_exclusion_policy(args.marker_core_exclusions, "excluded_core_tags")
        if app.CREATE_MARKERS and not hierarchy_only else empty_policies)
    scene_policies = app.services.load_exclusion_policy(args.scene_tag_exclusions, "excluded_scene_tags")
    return core_policies, scene_policies


def catalogs(app, settings, args, scene_policies):
    """Validate selected vocabularies against one hierarchy before Stash writes."""
    from stash_ai.config import validate_hierarchy_vocabulary
    from tqdm import tqdm
    write = args.report.write if hasattr(args, 'report') else tqdm.write
    hierarchy = None if args.no_hierarchy else app.services.load_tag_hierarchy(args.hierarchy)
    catalogs = {}
    for config in settings:
        source = config.source
        vocabulary = app.services.load_vocabulary(config)
        catalogs[source.key] = vocabulary
        if hierarchy is not None:
            validate_hierarchy_vocabulary(hierarchy, vocabulary.labels, source)
        write(f"{source.title}: {len(vocabulary.labels):,} labels; "
              f"hierarchy={'off' if hierarchy is None else str(len(hierarchy.category_parents)) + ' categories'}; "
              f"scene threshold={config.scene_threshold}, marker threshold={config.marker_threshold}.")
    from stash_ai.commands.hierarchy import combined_hierarchy
    merged_hierarchy = combined_hierarchy(app, args, scene_policies, hierarchy)
    if merged_hierarchy:
        write(f"AI: {len(merged_hierarchy.leaf_parents):,} unique labels; {len(merged_hierarchy.category_parents)} shared categories.")
    return catalogs, merged_hierarchy


def with_label_floors(app, settings):
    if app.TEMPORAL_POLICY.label_thresholds:
        from dataclasses import replace
        widened = []
        for config in settings:
            floors = {}
            for kind, ratio in [('scene', app.TEMPORAL_POLICY.scene_support_ratio),
                                ('marker', app.TEMPORAL_POLICY.marker_continue_ratio)]:
                limits = app.TEMPORAL_POLICY.limits(config.source.key, kind)
                if limits:
                    name = kind + '_cache_floor'
                    prior = getattr(config, name)
                    floors[name] = min(min(limits.values()) * ratio, 1. if prior is None else prior)
            widened.append(replace(config, **floors))
        settings = widened
    return settings
