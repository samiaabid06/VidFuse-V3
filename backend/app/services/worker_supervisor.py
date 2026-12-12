"""Starts the worker process with the API and restarts it if it stops unexpectedly."""

import logging
import multiprocessing
import threading

logger = logging.getLogger("uvicorn.error")

# The worker exits with this code when it cannot work at all (FFmpeg missing, ...).
SETUP_FAILED = 3
_RESTART_DELAY_SECONDS = 5
_STOP_TIMEOUT_SECONDS = 20


def _run_worker(stop) -> None:
    from app import worker

    raise SystemExit(worker.run(stop))


class WorkerSupervisor:
    def __init__(self) -> None:
        # 'spawn' behaves the same on Windows and Linux.
        self._context = multiprocessing.get_context("spawn")
        self._stop = self._context.Event()
        self._process = None
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _watch(self) -> None:
        while not self._stop.is_set():
            self._process = self._context.Process(
                target=_run_worker, args=(self._stop,), name="vidfuse-worker", daemon=True
            )
            self._process.start()
            self._process.join()
            if self._stop.is_set():
                return
            if self._process.exitcode == SETUP_FAILED:
                logger.error(
                    "The worker could not start, so videos will stay queued. "
                    "Fix the problem shown above and restart the server."
                )
                return
            if self._process.exitcode != 0:
                logger.warning("The worker stopped unexpectedly; restarting it.")
            self._stop.wait(_RESTART_DELAY_SECONDS)

    def stop(self) -> None:
        self._stop.set()  # the worker queues its current job again and exits
        self._thread.join(_STOP_TIMEOUT_SECONDS)
        if self._process is not None and self._process.is_alive():
            self._process.kill()
