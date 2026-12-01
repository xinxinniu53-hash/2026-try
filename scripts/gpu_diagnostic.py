"""Check the installed PyTorch wheel and the selected RTX PRO 5000."""
import argparse
import shutil
import subprocess

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--wheel-only", action="store_true",
                        help="Inspect compiled architectures on a machine without a GPU")
    args = parser.parse_args()

    print(f"PyTorch {torch.__version__}, compiled CUDA {torch.version.cuda}")
    if not torch.version.cuda:
        raise SystemExit("CUDA-enabled PyTorch is required.")
    if args.wheel_only:
        flags = torch._C._cuda_getArchFlags().split()
    else:
        if shutil.which("nvidia-smi"):
            subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,pci.device_id",
                            "--format=csv"], check=True)
        if not 0 <= args.gpu < torch.cuda.device_count():
            raise SystemExit(f"CUDA device {args.gpu} is unavailable.")
        flags = torch.cuda.get_arch_list()

    print("Compiled CUDA architectures", " ".join(flags))
    if "sm_120" not in flags:
        raise SystemExit("The installed wheel does not contain native sm_120 kernels.")
    if args.wheel_only:
        print("Wheel inspection passed. GPU execution was not attempted.")
        return

    device = torch.device("cuda", args.gpu)
    name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    print(f"{device} {name}, compute capability {capability[0]}.{capability[1]}")
    if capability != (12, 0) or "RTX PRO 5000" not in name:
        raise SystemExit("The selected device does not match the RTX PRO 5000 Blackwell target.")

    x = torch.randn(64, 64, device=device, requires_grad=True)
    (x @ x.T).square().mean().backward()
    torch.cuda.synchronize(device)
    if x.grad is None or not torch.isfinite(x.grad).all().item():
        raise SystemExit("CUDA forward/backward check produced invalid gradients.")
    print("RTX PRO 5000 CUDA forward and backward passed.")


if __name__ == "__main__":
    main()
