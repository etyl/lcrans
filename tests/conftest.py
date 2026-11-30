"""Run the Triton kernels in the interpreter (on CPU tensors) when there is
no CUDA device. Must run before triton or lcrans is imported."""

import os

try:
    import torch

    if not torch.cuda.is_available():
        os.environ.setdefault("TRITON_INTERPRET", "1")
except ImportError:  # torch is optional: the GPU tests skip
    pass

# The built-in routing costs (lcrans.tune): no GPU probe, nothing written to ~/.cache.
os.environ["LCRANS_TUNE"] = "0"
