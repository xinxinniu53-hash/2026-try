"""Reuse a Chemprop 2 fingerprint checkpoint in a separate Python environment."""
import json
import os
from pathlib import Path
import subprocess
import threading
import weakref

_WORKER = Path(__file__).with_name("chemprop_fingerprint_worker.py")


def _close(process, owner_pid):
    if os.getpid() != owner_pid:
        return
    if process.stdin is not None:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    if process.stdout is not None:
        process.stdout.close()


class ChempropFingerprint:
    """One long-lived encoder process per reward worker."""

    def __init__(self, python, checkpoint, device):
        self._arguments = (str(python), str(checkpoint), str(device))
        self._reset_worker()
        self._start()

    def _reset_worker(self):
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._process = None
        self._cleanup = None

    def __getstate__(self):
        return self._arguments

    def __setstate__(self, arguments):
        self._arguments = arguments
        self._reset_worker()

    def _read(self):
        response = self._process.stdout.readline()
        if not response:
            raise RuntimeError(
                "Chemprop fingerprint worker exited without a response. "
                "Check its stderr and rank_add_chemprop_python."
            )
        message = json.loads(response)
        if "error" in message:
            raise RuntimeError(f"Chemprop fingerprint worker: {message['error']}")
        return message

    def _start(self):
        python, checkpoint, device = self._arguments
        try:
            self._process = subprocess.Popen(
                [python, "-I", "-u", str(_WORKER), checkpoint, device],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", bufsize=1,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Chemprop 2 Python executable not found: {python}") from exc
        self._cleanup = weakref.finalize(self, _close, self._process, self._pid)
        try:
            self._read()
        except Exception:
            self.close()
            raise

    def close(self):
        if self._pid == os.getpid() and self._cleanup is not None:
            self._cleanup()
            self._process = None

    def __call__(self, smiles):
        if self._pid != os.getpid():
            # Never use a fork parent's pipe or lock.
            self._reset_worker()
        with self._lock:
            if self._process is None:
                self._start()
            try:
                self._process.stdin.write(json.dumps(smiles) + "\n")
                self._process.stdin.flush()
            except BrokenPipeError as exc:
                raise RuntimeError("Chemprop fingerprint worker exited during inference") from exc
            return self._read()["vector"]
