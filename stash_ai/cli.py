#!/usr/bin/env python
"""Stash AI command entry point; every invocation owns an explicit runtime."""
from __future__ import annotations

import sys

from stash_ai.runtime.context import RuntimeContext
from stash_ai.commands.modes import Command
from stash_ai.stash_api.transport import safe_error


def main(argv: list[str] | None = None, *, runtime: RuntimeContext | None = None) -> int:
    selected = sys.argv[1:] if argv is None else argv
    if selected and selected[0] == 'database':
        from stash_ai.db.snapshot import main as snapshot
        return snapshot(selected[1:])
    if selected and selected[0] == 'recognition':
        from stash_ai.recognition.cli import main as recognition_main
        return recognition_main(selected[1:])
    from stash_ai.commands.arguments import parse_args

    app = runtime if runtime is not None else RuntimeContext()
    args = parse_args(app, argv)
    if args.command is Command.RECONCILE_HISTORY:
        from stash_ai.history.reconcile import run as reconcile_history
        return reconcile_history(app, args)
    if args.command is Command.PRUNE_HISTORY:
        from stash_ai.history.retention import run as prune_history
        return prune_history(app, args)
    if args.command is Command.RUN_REPORT:
        from stash_ai.reports.runs import run as run_history_report
        return run_history_report(app, args)
    if args.command is Command.REUSE_REPORT:
        from stash_ai.reports.reuse import run as run_reuse_report
        return run_reuse_report(app, args)
    from stash_ai.runtime.report import RunReport
    from stash_ai.runtime.console import present
    from stash_ai.runtime.outcome import CommandOutcome
    from tqdm import tqdm
    if not hasattr(args, "report"):
        args.report = RunReport(args.verbose, tqdm.write)
    from stash_ai.history.lifecycle import RunHistory
    from contextlib import nullcontext
    with args.configuration_snapshot.use(), RunHistory(app, args) as history:
        args.report.preview = bool(app.DRY_RUN or args.dry_run)
        with present(args.report, getattr(args, 'progress_style', 'auto')), CommandOutcome(app, args) as outcome:
            timer = args.report.measure('command') if history.enabled else nullcontext()
            with timer:
                result = _execute(app, args)
            outcome.result = result
            history.result = result
            return result


def _execute(app, args):
    from stash_ai.commands import bootstrap
    from stash_ai.commands.dispatch import (
        run_database_command, run_standalone_command, run_saved_merge_command, run_merged)
    result = run_database_command(app, args)
    if result is not None:
        return result

    from stash_ai.runtime.console import phase
    with phase(args.report, 'setup'):
        hierarchy_only, cleanup_only = bootstrap.runtime_options(app, args)
    result = run_standalone_command(app, args)
    if result is not None:
        return result
    with phase(args.report, 'setup'):
        settings = bootstrap.selected_settings(app, args)
    if args.command is Command.DOWNLOAD:
        bootstrap.download_models(app, settings)
        return 0
    with phase(args.report, 'setup'):
        core_policies, scene_policies = bootstrap.policies(
            app, args, hierarchy_only=hierarchy_only, cleanup_only=cleanup_only)
        settings = bootstrap.with_label_floors(app, settings)
    if cleanup_only:
        from stash_ai.cleanup.run import CleanupRun
        return CleanupRun(app, settings, args, core_policies, scene_policies).run()
    result = run_saved_merge_command(app, settings, args, core_policies, scene_policies)
    if result is not None:
        return result
    with phase(args.report, 'vocabulary setup'):
        catalogs, merged_hierarchy = bootstrap.catalogs(
            app, settings, args, scene_policies)
    if args.command is Command.VALIDATE_HIERARCHY:
        print("Vocabularies/hierarchies validated. No Stash requests or model weights loaded.")
        return 0
    if args.command is Command.SYNC_HIERARCHY:
        from stash_ai.commands.hierarchy import run_hierarchy
        return run_hierarchy(app, args, catalogs, merged_hierarchy, scene_policies)
    return run_merged(app, settings, args, catalogs, merged_hierarchy, core_policies, scene_policies)

def run() -> int:
    """CLI exit handling shared by the root launcher."""
    runtime = None
    try:
        if sys.argv[1:2] != ['recognition']:
            runtime = RuntimeContext()
        return main(runtime=runtime)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        import os
        key = runtime.STASH_API_KEY if runtime is not None else os.getenv('STASH_API_KEY', '')
        print(f"ERROR: {safe_error(exc, api_key=key)}", file=sys.stderr)
        for note in getattr(exc, '__notes__', ()):
            print(f"  {safe_error(note, api_key=key)}", file=sys.stderr)
        return 1
