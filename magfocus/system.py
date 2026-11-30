"""Full system: precomputed medium responses, particles, drift, camera,
TM acquisition (Hadamard + 4-step phase shifting) and ground-truth evaluation."""
import numpy as np
from scipy.linalg import hadamard
from .optics import Grid, LeeDMD, Sandwich, precompute_medium, C64
from .particle import ParticleOptics, ParticleWindow
from .mechanics import actuation


class System:
    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.rng = np.random.default_rng(cfg["seed"])
        g = self.g = Grid(cfg)
        lee = self.lee = LeeDMD(g)
        self.coef, self.phis, frac = lee.basis()
        log(f"  Lee basis J={self.coef.shape[1]} energy={frac[-1]:.5f}, iris NA={lee.na_iris:.3f}")
        self.N = lee.mp_x.size
        import os, pickle
        cache = cfg.get("cache_file")
        if cache and os.path.exists(cache):
            with open(cache, "rb") as fh:
                self.meds, self.pre, st = pickle.load(fh)
            self.rng.bit_generator.state = st
            log("  loaded precomputed media from cache")
        else:
            self.meds, self.pre = [], []
            for s in range(2):                   # medium realisations a, b (for drift)
                med = Sandwich(g, self.rng)
                self.meds.append(med)
                log(f"  precomputing medium state {'ab'[s]} ...")
                self.pre.append(precompute_medium(g, lee, med, self.coef, self.phis, log=log))
            if cache:
                with open(cache, "wb") as fh:
                    pickle.dump((self.meds, self.pre, self.rng.bit_generator.state), fh, protocol=4)
        self.H = hadamard(self.N).astype(np.float32)
        self.part_optics = {}
        self.exposure = None

    # ------------------------------------------------------------ particles
    def optics_for(self, name):
        if name not in self.part_optics:
            self.part_optics[name] = ParticleOptics(self.g, name)
        return self.part_optics[name]

    def make_particles(self, name, positions_um):
        """positions_um: list of (x, y, h). Builds analysis windows."""
        g, cfg = self.g, self.cfg
        po = self.optics_for(name)
        R = cfg["roi_part"]
        off = g.n // 2 - R // 2
        parts = []
        for (x, y, h) in positions_um:
            cx = int(round(x / g.dx)) + g.n // 2 - off
            cy = int(round(y / g.dx)) + g.n // 2 - off
            win = ParticleWindow(g, po, (cy, cx),
                                 [p["ovr"] for p in self.pre], [p["ref_ovr"] for p in self.pre])
            parts.append(dict(name=name, po=po, win=win, pos0=np.array([x, y, h], float)))
        return parts

    # ------------------------------------------------------------ frames
    def _coef_matrix(self, levels):
        """levels (F, N) -> coefficient matrices per basis j: (J, F, N)."""
        return np.moveaxis(self.coef[levels], -1, 0)

    def fields(self, levels, ref_on, parts, positions, state, green_cache):
        """Complex camera fields (F, P) for patterns, split as (ref part, signal part)."""
        pre = self.pre[state]
        Cj = self._coef_matrix(levels)
        sig = np.zeros((levels.shape[0], pre["cam"].shape[-1]), C64)
        for j in range(Cj.shape[0]):
            sig += Cj[j] @ pre["cam"][j]
        ref = (pre["ref_cam"][None, :] * ref_on).astype(C64) if ref_on else None
        refp = np.zeros_like(pre["ref_cam"])
        for p, pos in zip(parts, positions):
            G = green_cache(p, pos, state)                           # (nb, P)
            a_basis, a_ref = p["win"].alpha(state, *pos)            # (J,N,nb), (nb,)
            a = np.zeros((levels.shape[0], a_basis.shape[-1]), C64)
            for j in range(Cj.shape[0]):
                a += Cj[j] @ a_basis[j]
            sig += a @ G
            if ref_on and self.cfg.get('ref_particle_scatter', True):
                refp += a_ref @ G
        if ref_on:
            ref = ref + refp[None]
        return ref, sig

    def make_green_cache(self):
        cache = {}

        def get(p, pos, state):
            key = (id(p), state, tuple(np.round(pos, 4)))
            if key not in cache:
                cache[key] = p["po"].green(self.meds[state], *pos)
            return cache[key]
        return get

    # ------------------------------------------------------------ drift
    def rho(self, t):
        tau = self.cfg["tau_c_s"]
        return np.exp(-np.asarray(t) / tau)

    # ------------------------------------------------------------ acquisition
    def measure_tm(self, t0, parts, block_positions, psi, gcache, noise=None):
        noise = self.cfg.get('noise', True) if noise is None else noise
        """One TM acquisition. block_positions: list (n_blocks) of lists of positions."""
        cfg = self.cfg
        N, H = self.N, self.H
        thetas = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])
        base = np.where(H > 0, 0.0, np.pi)                          # (p, n)
        tot = (base[:, None, :] + thetas[None, :, None]).reshape(4 * N, N)
        levels = (np.round(tot / (np.pi / 4)).astype(int)) % 8
        th_frame = np.tile(thetas, N)
        F = levels.shape[0]
        t = t0 + np.arange(F) / cfg["fps"]
        nbk = len(block_positions)
        edges = np.linspace(0, F, nbk + 1).astype(int)
        I = np.empty((F, cfg["cam_roi"] ** 2), np.float32)
        for b in range(nbk):
            sl = slice(edges[b], edges[b + 1])
            r = self.rho(t[sl])[:, None]
            s = np.sqrt(np.clip(1 - r ** 2, 0, None))
            E = 0
            for state, wgt in ((0, r), (1, s)):
                if state == 1 and np.all(s == 0):
                    continue
                ref, sig = self.fields(levels[sl], True, parts, block_positions[b], state, gcache)
                E = E + wgt * (ref + np.exp(1j * psi) * sig)
            I[sl] = np.abs(E) ** 2
        if self.exposure is None:
            self.exposure = cfg["mean_fill"] * cfg["full_well_e"] / I.mean()
        I *= self.exposure
        if noise:
            I *= (1 + cfg["laser_rin"] * self.rng.standard_normal((F, 1))).astype(np.float32)
            I = self.rng.poisson(np.clip(I, 0, None)).astype(np.float32)
            I += cfg["read_noise_e"] * self.rng.standard_normal(I.shape).astype(np.float32)
            step = cfg["full_well_e"] / 2 ** cfg["adc_bits"]
            I = np.clip(np.round(I / step) * step, 0, cfg["full_well_e"])
        if cfg.get("frame_norm", True):
            m = I.mean(1, keepdims=True)
            I = I * (m.mean() / m)
        Th = (I.reshape(N, 4, -1) * np.exp(-1j * thetas)[None, :, None]).sum(1) / 4  # (p, P)
        T = (Th.T @ H) / N                                          # (P, N)
        return T.astype(C64), t[-1]

    # ------------------------------------------------------------ ground truth
    def incident(self, p, pos, t):
        """e[n, q]: incident field at the particle for macropixel n at level q."""
        r = float(self.rho(t)); s = np.sqrt(max(1 - r * r, 0))
        e = 0
        for state, w in ((0, r), (1, s)):
            if w == 0:
                continue
            a_basis, _ = p["win"].alpha(state, *pos)
            e = e + w * np.einsum("qj,jn->nq", self.coef, a_basis[:, :, 0])
        return e

    def ideal_levels(self, e):
        q = np.argmax((e * 1.0).real, axis=1)
        for _ in range(3):
            tot = e[np.arange(len(q)), q].sum()
            q = np.argmax((e * np.exp(-1j * np.angle(tot))).real, axis=1)
        return q

    @staticmethod
    def levels_from_vector(v):
        return (np.round(np.angle(v) / (np.pi / 4)).astype(int)) % 8

    def enhancement(self, e, q):
        I = np.abs(e[np.arange(len(q)), q].sum()) ** 2
        Irand = np.sum(np.mean(np.abs(e) ** 2, axis=1))
        return I / Irand

    # ------------------------------------------------------------ images
    def plane_image(self, levels, t, h, ref_on=False):
        g, cfg = self.g, self.cfg
        R = cfg["roi_part"]
        r = float(self.rho(t)); s = np.sqrt(max(1 - r * r, 0))
        U = 0
        for state, w in ((0, r), (1, s)):
            if w == 0:
                continue
            pre = self.pre[state]
            Cj = self._coef_matrix(levels[None])[:, 0]              # (J, N)
            u = sum(Cj[j] @ pre["ovr"][j] for j in range(Cj.shape[0]))
            if ref_on:
                u = u + pre["ref_ovr"]
            U = U + w * u
        U = U.reshape(R, R)
        import scipy.fft as sf
        k = 2 * np.pi * sf.fftfreq(R, g.dx)
        KX, KY = np.meshgrid(k, k)
        kz = np.sqrt(np.maximum((g.k0 * g.nl) ** 2 - KX ** 2 - KY ** 2, 0))
        U = sf.ifft2(sf.fft2(U) * np.exp(-1j * kz * h))
        return np.abs(U) ** 2

    def camera_image(self, levels, t, parts, positions, gcache, ref_on=False):
        r = float(self.rho(t)); s = np.sqrt(max(1 - r * r, 0))
        E = 0
        for state, w in ((0, r), (1, s)):
            if w == 0:
                continue
            ref, sig = self.fields(levels[None], ref_on, parts, positions, state, gcache)
            E = E + w * (sig + (ref if ref_on else 0))
        n = self.cfg["cam_roi"]
        return (np.abs(E[0]) ** 2).reshape(n, n)
