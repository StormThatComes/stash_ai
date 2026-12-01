"""Stop this solver's trial processes before releasing their replay workspace."""

GRACE_SECONDS = 2.


def shutdown(executor, *, stopping):
    # CPython drops both handles on shutdown(wait=False), including when called
    # by kill_workers(). Keep them so the grace period covers worker finalizers
    # and we can still join the manager after a forced stop.
    manager = executor._executor_manager_thread
    manager_started = manager is not None and manager.ident is not None
    workers = tuple(executor._processes.values())
    results = executor._result_queue
    try:
        executor.shutdown(wait=False, cancel_futures=True)
        if manager_started:
            manager.join(GRACE_SECONDS if stopping else None)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
        # A killed worker can leave a partial message on the result pipe. Drop
        # the parent writer so the manager reading that message receives EOF.
        results._writer.close()
        if manager_started:
            manager.join()
        else:
            # Ctrl+C can interrupt the first submit before the manager starts.
            for worker in workers:
                worker.join()
        results.close()
