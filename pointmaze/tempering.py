"""STEER and TSR inside the verifier-guided DDIM planning loop.

The planner is guided (TFG), so a swap uses the segment energy between the two replicas' states at the
current level rather than the per-trajectory tally; both are available here.
"""
import torch

from steer import lambda_ladder, path_integral, score_scale


class Tempering:
    def __init__(self, lam_start, lam_end, M, swap, device, generator=None, energy='segment'):
        self.lams = lambda_ladder(lam_start, lam_end, M, 'linear', device=device, dtype=torch.float32)
        self.rung = torch.arange(M, device=device)
        self.swap, self.gen, self.energy = swap, generator, energy
        self.log_p = self.prev = None
        self.accepts = []

    def _trajectory(self, y, s, sig):
        """log p_t of every row up to a shared constant."""
        if self.prev is None:
            seg = (0.5 * (s[1:] + s[:-1]) * (y[1:] - y[:-1])).sum(-1)
            self.log_p = torch.cat([seg.new_zeros(1), seg.cumsum(0)])
        else:
            y0, s0, sig0 = self.prev
            self.log_p = self.log_p + (s0 * (y - y0)).sum(-1) - 0.5 * (sig0 ** 2 - sig ** 2) * (s0 ** 2).sum(-1)
        self.prev = (y, s, sig)

    @torch.no_grad()
    def _swap(self, ab, y, s):
        c = score_scale(ab, self.lams)
        row = torch.argsort(self.rung)
        for j in range(len(self.lams) - 1):
            a, b = int(row[j]), int(row[j + 1])
            if self.energy == 'segment':
                d_log_p = path_integral(y[a], y[b], s[a], s[b])
            else:
                d_log_p = self.log_p[b] - self.log_p[a]
            logr = (c[j] - c[j + 1]) * d_log_p
            self.accepts.append(float(logr.clamp(max=0).exp()))
            if torch.rand((), generator=self.gen, device=logr.device).log() < logr:
                self.rung[a], self.rung[b] = j + 1, j
                row[j], row[j + 1] = b, a

    def __call__(self, x, x0, ab):
        """x: rows at alpha_bar = ab; x0: the planner's x0 prediction. Returns the tempered x0."""
        ab = torch.as_tensor(ab, dtype=x.dtype, device=x.device)
        if self.swap:
            with torch.no_grad():
                B = len(x)
                y = x.detach().reshape(B, -1) / ab.sqrt()
                sig = ((1 - ab) / ab).sqrt()
                s = (x0.detach().reshape(B, -1) - y) / sig ** 2
                if self.energy == 'trajectory':
                    self._trajectory(y, s, sig)
                self._swap(ab, y, s)
        c = score_scale(ab, self.lams[self.rung]).view(-1, *[1] * (x.dim() - 1))
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt() * c
        return (x - (1 - ab).sqrt() * eps) / ab.sqrt()
