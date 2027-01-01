

import os as _os
import sys as _sys
from importlib import metadata as _metadata

if _sys.platform.startswith("linux"):  # MLX's CUDA backend reads these at its first kernel
    # MLX runs fp32 matmuls in TF32 (10-bit mantissa) by default: errors of ~1e-4 in the kinematics. bf16 is unaffected.
    _os.environ.setdefault("MLX_ENABLE_TF32", "0")
    # Compiling the learner's fused kernels takes minutes the first time; MLX's own cache is in /tmp, lost at a reboot.
    # A directory set here is used as it is, so it carries the MLX version, as MLX's own does.
    _os.environ.setdefault("MLX_PTX_CACHE_DIR", _os.path.join(
        _os.environ.get("XDG_CACHE_HOME") or _os.path.expanduser("~/.cache"), "macmimic", "mlx", _metadata.version("mlx")))  # fmt: skip
