"""kiln launcher: cap PyTorch's VRAM before running an sd-scripts entry point.

Windows never reports CUDA out-of-memory by default: the driver quietly spills
into shared system RAM and training becomes 10-20x slower. Capping the caching
allocator at the VRAM that is actually free makes PyTorch recycle its own
cached blocks instead (and raise a real OOM if it truly needs more, which kiln
retries with the optimizer states moved to system RAM).
"""

import os
import runpy
import sys

frac = float(os.environ.get("KILN_VRAM_FRACTION", "0") or 0)
if frac > 0:
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(frac, 0.98), 0)

# kiln's own modules (kiln_optim) sit next to this launcher.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
