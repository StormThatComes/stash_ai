"""CI-only pytest plugin. Keep whole modules together and use normal pytest discovery."""
from bisect import bisect_right


# Each boundary starts a new shard. The last boundary halves the measured
# runtime of the replay and solver shard in Actions run 46219479633.
BOUNDARIES = (
    'tests/test_recognition_gpu_memory.py',
    'tests/test_recognition_replay_checkpoints.py',
    'tests/test_recognition_solver_diagnostics.py',
)


def pytest_addoption(parser):
    choices = tuple(str(i) for i in range(1, len(BOUNDARIES) + 2))
    parser.addoption('--ci-shard', choices=choices, help='Linux CI shard to collect')


def shard_number(relative_path):
    return 1 + bisect_right(BOUNDARIES, relative_path)


def pytest_ignore_collect(collection_path, config):
    shard = config.getoption('--ci-shard')
    if shard is not None and collection_path.is_file():
        path = collection_path.relative_to(config.rootpath).as_posix()
        if shard_number(path) != int(shard):
            return True
    return None
