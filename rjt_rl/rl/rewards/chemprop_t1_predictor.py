"""Run Chemprop 2 T1 MVE prediction in its own Python environment."""
import json
import os
from pathlib import Path
import subprocess
import threading
import weakref

_WORKER = Path(__file__).with_name("chemprop_t1_predictor_worker.py")


def _close(process, owner_pid):
    if os.getpid() != owner_pid:
        return
    if process.stdin is not None:
        try:
            process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    if process.stdout is not None:
        process.stdout.close()


class ChempropT1Predictor:
    """One long-lived Chemprop 2 process per reward worker."""

    def __init__(self, python, checkpoints, fingerprint_checkpoint, device):
        if len(checkpoints) != 3:
            raise ValueError(f"Expected exactly three T1 checkpoints, got {len(checkpoints)}")
        self._arguments = (
            str(python),
            *(str(Path(path).resolve()) for path in checkpoints),
            str(Path(fingerprint_checkpoint).resolve()),
            str(device),
        )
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
                "Chemprop T1 prediction worker exited without a response. "
                "Check the Chemprop 2 environment and checkpoint paths."
            )
        message = json.loads(response)
        if "error" in message:
            raise RuntimeError(f"Chemprop T1 prediction worker: {message['error']}")
        return message

    def _start(self):
        python, *arguments = self._arguments
        try:
            self._process = subprocess.Popen(
                [python, "-I", "-u", str(_WORKER), *arguments],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Chemprop 2 Python executable not found: {python}"
            ) from exc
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
            # Do not reuse a fork parent's pipe or lock.
            self._reset_worker()
        with self._lock:
            if self._process is None:
                self._start()
            try:
                self._process.stdin.write(json.dumps(smiles) + "\n")
                self._process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(
                    "Chemprop T1 prediction worker exited during inference"
                ) from exc
            response = self._read()
            predictions = response.get("predictions")
            variances = response.get("aleatoric_variances")
            if not isinstance(predictions, list) or len(predictions) != 3:
                raise RuntimeError("Chemprop T1 worker returned invalid predictions")
            if not isinstance(variances, list) or len(variances) != 3:
                raise RuntimeError("Chemprop T1 worker returned invalid aleatoric variances")
            if not isinstance(response.get("aleatoric_available"), bool):
                raise RuntimeError("Chemprop T1 worker did not report aleatoric-variance capability")
            fingerprint = response.get("fingerprint")
            if not isinstance(fingerprint, list) or len(fingerprint) != 300:
                raise RuntimeError("Chemprop T1 worker returned an invalid 300-dimensional fingerprint")
            return response
