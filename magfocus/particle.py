"""Particle response in the sandwich: incident multipole projections (alpha)
from the particle-plane field and output Green's functions through the lower
coverslip and output tape stack, using the separable scalar Mie kernel."""
import numpy as np
import scipy.fft as sf
from .mie import ScalarKernel, particle_optics
from .optics import C64


class ParticleOptics:
    def __init__(self, g, name):
        cfg = g.cfg
        self.g = g
        self.name = name
        self.opt = particle_optics(name, cfg["wavelength_um"], g.nl)
        self.kl = g.k0 * g.nl
        # incoming cone (grid NA) + forward hemisphere outgoing
        na_grid = cfg["wavelength_um"] / (2 * g.dx)
        th_in = np.arcsin(min(na_grid / g.nl, 1.0))
        self.K = ScalarKernel(self.opt["x"], self.opt["m"], mu_min=np.cos(th_in + np.pi / 2),
                              lmax=cfg["mie_lmax"])
        kz = np.sqrt(np.maximum(self.kl ** 2 - g.kt2, 0.0))
        self.kz_eff = np.maximum(kz, 0.05 * self.kl)
        cos_t = kz / self.kl
        phi = np.arctan2(g.ky, g.kx)
        B = self.K.basis(cos_t, phi)                                # (nb, n, n)
        C = -(1 / (2 * np.pi * self.kl)) * g.dk ** 2
        prop = (g.kt2 < self.kl ** 2)
        self.Psi0 = (C * self.K.s_b[:, None, None] * B / self.kz_eff * prop).astype(C64)
        self.nb = self.K.nb
        self.origin = (g.n // 2) * g.dx                             # x=0 is grid index n//2

    def spectrum(self, alpha):
        """Plane-wave amplitudes of the scattered field for multipole weights alpha."""
        return np.tensordot(alpha, self.Psi0, axes=(0, 0))

    def green(self, med, xp, yp, h):
        """Camera fields (nb, P) of each multipole term for a particle at (xp, yp)
        [um from grid centre], height h [um] above the lower coverslip."""
        g = self.g
        ph = np.exp(-1j * (g.kx * (xp + self.origin) + g.ky * (yp + self.origin))).astype(C64)
        spec = self.Psi0 * ph
        # field is defined at the particle plane: propagate h of liquid first
        cam = med.ref_to_camera(spec * (g.n * g.n), spectral=True, extra_liquid_um=h)
        return cam.reshape(self.nb, -1)

    def flux_test(self):
        """Scattered power for a unit plane wave at normal incidence vs Mie theory
        (restricted to the propagating band of the grid)."""
        g = self.g
        B0 = self.K.basis(np.array([1.0]), np.array([0.0]))[:, 0]
        A = self.spectrum(B0.astype(C64))
        kz = np.sqrt(np.maximum(self.kl ** 2 - g.kt2, 0.0))
        flux = (g.L ** 2) * np.sum(np.abs(A) ** 2 * kz / self.kl)
        from .mie import mie
        na_grid = g.cfg["wavelength_um"] / (2 * g.dx)
        thmax = np.arcsin(min(na_grid / g.nl, 1.0))
        th = np.linspace(0, thmax, 2000)
        S1, S2, *_ = mie(self.opt["x"], self.opt["m"], np.cos(th))
        S = 0.5 * (S1 + S2)
        # grid band is a square; compare against the inscribed circle as a bound
        theo = (1 / self.kl ** 2) * np.trapezoid(np.abs(S) ** 2 * 2 * np.pi * np.sin(th), th)
        return flux, theo


class ParticleWindow:
    """Windowed plane-wave decomposition of the stored particle-plane fields
    around one particle; gives alpha (multipole weights) for any nearby position."""

    def __init__(self, g, po: ParticleOptics, center_idx, ovr_list, ref_list):
        cfg = g.cfg
        self.g, self.po = g, po
        R, W = cfg["roi_part"], cfg["win_part"]
        self.W = W
        cy, cx = center_idx
        self.cy, self.cx = cy, cx
        off = g.n // 2 - R // 2
        self.center_um = ((cy + off - g.n // 2) * g.dx, (cx + off - g.n // 2) * g.dx)
        k = 2 * np.pi * sf.fftfreq(W, g.dx)
        KX, KY = np.meshgrid(k, k, indexing="xy")
        self.kx, self.ky = KX.ravel(), KY.ravel()
        kl = po.kl
        kz = np.sqrt(np.maximum(kl ** 2 - (self.kx ** 2 + self.ky ** 2), 0.0))
        self.kz = kz
        self.B = po.K.basis(kz / kl, np.arctan2(self.ky, self.kx)).reshape(po.nb, -1).T  # (W2, nb)
        hann = np.hanning(W + 1)[:-1]
        win = np.outer(hann, hann)
        win = win / win[W // 2, W // 2]
        self.win = win.astype(np.float32)
        self.A = []          # per state: (J, N, W2)
        self.Aref = []       # per state: (W2,)
        for ovr, ref in zip(ovr_list, ref_list):
            J, N, _ = ovr.shape
            o = ovr.reshape(J, N, R, R)[:, :, cy - W // 2:cy + W // 2, cx - W // 2:cx + W // 2]
            a = sf.fft2(sf.ifftshift(o * self.win, axes=(-2, -1)), axes=(-2, -1)) / W ** 2
            self.A.append(a.reshape(J, N, -1).astype(C64))
            r = ref.reshape(R, R)[cy - W // 2:cy + W // 2, cx - W // 2:cx + W // 2]
            ar = sf.fft2(sf.ifftshift(r * self.win)) / W ** 2
            self.Aref.append(ar.ravel().astype(C64))

    def alpha(self, state, xp, yp, h):
        dx_ = xp - self.center_um[1]
        dy_ = yp - self.center_um[0]
        ph = np.exp(1j * (self.kx * dx_ + self.ky * dy_) - 1j * self.kz * h)
        M = (ph[:, None] * self.B).astype(C64)                       # (W2, nb)
        return self.A[state] @ M, self.Aref[state] @ M               # (J,N,nb), (nb,)
