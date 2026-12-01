from __future__ import annotations

import logging
import pickle
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import numpy as np
import torch

from rjt_rl.rl.agents.rjt_ppo import RJTPPO
from rjt_rl.rl.envs.mol_env_base import MolEnvBase
from rjt_rl.rl.envs.simple_history import SimpleHistory

logger = logging.getLogger(__name__)


def _plain_history_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


class SnapshotHook:
    def __init__(self, freq: Optional[int], file_name: str, out_dir: str):
        self.freq = freq
        self.path = Path(out_dir) / file_name

    def __call__(self, env: MolEnvBase, agent: RJTPPO, t: int) -> None:
        if self.freq is None or t % self.freq != 0:
            return

        target = {"snapshot_version": 2}
        for name in agent.saved_attributes:
            value = getattr(agent, name, None)
            if value is not None:
                target[name] = value.state_dict()

        kind, keys, pos, has_gauss, cached_gaussian = np.random.get_state()
        target["random_states"] = (
            random.getstate(),
            (kind, keys.tolist(), pos, has_gauss, cached_gaussian),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(agent.device) if agent.device.type == "cuda" else None,
        )
        target["current_step"] = t
        target["current_episode"] = env.episode
        if isinstance(env.history, SimpleHistory):
            target["history_records"] = [
                {key: _plain_history_value(value) for key, value in record.items()}
                for record in env.history.records
            ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as staging:
            staging_path = Path(staging.name)
            try:
                torch.save(target, staging)
                staging.flush()
                staging_path.replace(self.path)
            finally:
                staging_path.unlink(missing_ok=True)


def load_snap_file(
    env: MolEnvBase, agent: RJTPPO, file_name: str, *, trusted_legacy: bool = False
) -> int:
    logger.info("Load snapshot: %s", file_name)
    snapshot = torch.load(file_name, map_location="cpu", weights_only=not trusted_legacy)
    version = snapshot.get("snapshot_version", 1)
    if version not in (1, 2):
        raise ValueError(f"Unsupported PPO snapshot version {version}")

    if "env_history" in snapshot:
        if not trusted_legacy:
            raise ValueError("Legacy PPO history requires a trusted snapshot")
        env.history = pickle.loads(snapshot["env_history"])
    if isinstance(env.history, SimpleHistory) and "history_records" in snapshot:
        env.history.records = snapshot["history_records"]
    env.episode = snapshot["current_episode"]

    for name in agent.saved_attributes:
        value = getattr(agent, name, None)
        if value is None:
            continue
        state = snapshot[name]
        value.load_state_dict(state.state_dict() if version == 1 else state)

    if "random_states" in snapshot:
        py_state, np_state, cpu_rng, cuda_rng = snapshot["random_states"]
        random.setstate(py_state)
        kind, keys, pos, has_gauss, cached_gaussian = np_state
        np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached_gaussian))
        torch.set_rng_state(cpu_rng)
        if agent.device.type == "cuda" and cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, agent.device)

    return snapshot["current_step"]
