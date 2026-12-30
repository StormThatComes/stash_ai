"""Run disjoint Windows lifecycle partitions on separate Actions runners.

Full core runs separate model smoke and inspector replay, rebuilds, and replay
checkpoints across three runners. Video runs use two shards. The PR manifest
runs representative boundaries together.
"""
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SHARDS = {'core': (1, 2, 3), 'video': (1, 2)}
# Core 1 also loads models, traces filesystem writes and runs the desktop inspector.
# Place the longer replay suites using timings from full Windows CI runs.
FULL_CORE_PLACEMENT = {
    'tests/test_recognition_command_profile.py': 2,
    'tests/test_recognition_rebuild_cache.py': 2,
    'tests/test_recognition_publication_ownership.py': 3,
    # Leave replay checkpoint recovery room on runner 3. The retained
    # benchmark alone took 103-303 s in five full Windows jobs.
    'tests/test_recognition_retained_benchmark.py': 1,
    'tests/test_recognition_solver_progress.py': 3,
}


def _full_video_shard(index, path):
    # Alternating files put the costly model and portrait suites on runner 2.
    # Removal alone took 5+ minutes in both complete Windows timing pairs.
    if path == 'tests/test_recognition_portrait_removal.py':
        return 1
    if path in ('tests/test_recognition_aura.py', 'tests/test_recognition_best_available.py',
                'tests/test_recognition_vtt_portraits.py'):
        return 2
    return 1 + index % 2


def _full_core_shard(index, path):
    return FULL_CORE_PLACEMENT.get(path, (1, 2, 1, 3)[index % 4])


def selected(suite, shard, root=ROOT, *, profile='full'):
    if suite not in SHARDS or shard not in SHARDS[suite]:
        raise ValueError('Expected core shards 1/2/3 or video shards 1/2')
    if profile not in {'full', 'pr'} or (profile == 'pr' and shard != 1):
        raise ValueError('The Windows PR profile uses only shard 1')
    suffix = '-pr' if profile == 'pr' else ''
    paths = (root / '.github/ci' / f'windows-{suite}{suffix}.txt').read_text().splitlines()
    if len(paths) != len(set(paths)) or len(paths) < 2:
        raise ValueError('Lifecycle manifest must contain distinct test modules')
    if profile == 'pr':
        return paths
    if suite == 'core':
        return [path for index, path in enumerate(paths) if _full_core_shard(index, path) == shard]
    return [path for index, path in enumerate(paths) if _full_video_shard(index, path) == shard]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=('core', 'video'))
    parser.add_argument('shard', type=int, choices=sorted({s for shards in SHARDS.values() for s in shards}))
    parser.add_argument('--profile', choices=('full', 'pr'), default='full')
    args, pytest_options = parser.parse_known_args()
    import pytest
    # Verbose node IDs make an interrupted/slow lifecycle visible in live logs.
    paths = selected(args.suite, args.shard, profile=args.profile)
    raise SystemExit(pytest.main(['-v', *paths, *pytest_options]))


if __name__ == '__main__':
    main()
