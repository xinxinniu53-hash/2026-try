import torch


def resolve_device(gpu: int | None) -> torch.device:
    """Resolve a visible GPU index. Negative indexes select CPU."""
    if gpu is None or gpu < 0:
        return torch.device("cpu")
    count = torch.cuda.device_count()
    if gpu >= count:
        raise RuntimeError(f"CUDA device {gpu} requested, but only {count} visible")
    return torch.device("cuda", gpu)
