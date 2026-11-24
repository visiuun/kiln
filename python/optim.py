"""Full-precision AdamW whose optimizer states live in system RAM.

The two fp32 moment buffers are the largest thing a LoRA run keeps on the GPU
after the frozen base model (~0.9 GB for an SDXL rank-32 LoRA). Keeping them in
pinned system memory and streaming them through the GPU in small chunks frees
that VRAM with the exact same fp32 math as torch.optim.AdamW, unlike 8-bit AdamW
which quantises the states. Only one chunk (CHUNK bytes per state) is on the GPU
at a time; the next chunk uploads while the current one computes.
"""

import math

import torch

CHUNK = 64 << 20  # bytes of each moment buffer on the GPU at once


class OffloadAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))
        self.pin = torch.cuda.is_available()
        self.copy_stream = torch.cuda.Stream() if self.pin else None

    def _state(self, p):
        st = self.state[p]
        if not st:
            st["step"] = 0
            st["exp_avg"] = torch.zeros(p.shape, dtype=torch.float32, pin_memory=self.pin)
            st["exp_avg_sq"] = torch.zeros(p.shape, dtype=torch.float32, pin_memory=self.pin)
        return st

    def _chunks(self, params):
        out, cur, size = [], [], 0
        for p in params:
            cur.append(p)
            size += p.numel() * 4
            if size >= CHUNK:
                out.append(cur)
                cur, size = [], 0
        if cur:
            out.append(cur)
        return out

    def _upload(self, chunk):
        ctx = torch.cuda.stream(self.copy_stream) if self.copy_stream else _null()
        with ctx:
            m = [self.state[p]["exp_avg"].to(p.device, non_blocking=True) for p in chunk]
            v = [self.state[p]["exp_avg_sq"].to(p.device, non_blocking=True) for p in chunk]
        return m, v

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        main = torch.cuda.current_stream() if self.pin else None
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            params = [p for p in group["params"] if p.grad is not None]
            # Params are created together, so every one shares the same step count.
            by_step = {}
            for p in params:
                st = self._state(p)
                st["step"] += 1
                by_step.setdefault(st["step"], []).append(p)
            for t, ps in by_step.items():
                c1, c2 = 1 - b1**t, math.sqrt(1 - b2**t)
                chunks = self._chunks(ps)
                nxt = self._upload(chunks[0])
                for i, chunk in enumerate(chunks):
                    m, v = nxt
                    if main is not None:
                        main.wait_stream(self.copy_stream)
                    if i + 1 < len(chunks):
                        nxt = self._upload(chunks[i + 1])
                    w = [p if p.dtype == torch.float32 else p.float() for p in chunk]
                    g = [p.grad.float() for p in chunk]
                    torch._foreach_mul_(w, 1 - lr * wd)
                    torch._foreach_lerp_(m, g, 1 - b1)
                    torch._foreach_mul_(v, b2)
                    torch._foreach_addcmul_(v, g, g, value=1 - b2)
                    denom = torch._foreach_sqrt(v)
                    torch._foreach_div_(denom, c2)
                    torch._foreach_add_(denom, eps)
                    torch._foreach_addcdiv_(w, m, denom, value=-lr / c1)
                    for p, x in zip(chunk, w):
                        if x is not p:
                            p.copy_(x)
                    for p, a, b in zip(chunk, m, v):
                        self.state[p]["exp_avg"].copy_(a, non_blocking=True)
                        self.state[p]["exp_avg_sq"].copy_(b, non_blocking=True)
                        # The GPU copies are freed once these downloads finish.
                        if main is not None:
                            a.record_stream(main)
                            b.record_stream(main)
        if main is not None:
            # The pinned copies must land before the next step reads them.
            torch.cuda.synchronize()
        return loss


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
