"""Fourier optics: Lee hologram + iris, multi-screen beam propagation through
the tape/glass/liquid sandwich, and precomputation of all linear responses."""
import numpy as np
import scipy.fft as sf
from .config import derived

C64 = np.complex64


class Grid:
    def __init__(self, cfg):
        d = derived(cfg)
        self.cfg, self.d = cfg, d
        self.n = cfg["grid_n"]
        self.dx = d["dx"]
        self.L = d["L"]
        self.k0 = d["k0"]
        self.nl = d["n_liquid"]
        self.x = (np.arange(self.n) - self.n // 2) * self.dx
        k = 2 * np.pi * sf.fftfreq(self.n, self.dx)
        self.kx, self.ky = np.meshgrid(k, k, indexing="xy")
        self.kt2 = self.kx ** 2 + self.ky ** 2
        self.dk = 2 * np.pi / self.L
        f = sf.fftfreq(self.n)                       # cycles / px
        self.fx, self.fy = np.meshgrid(f, f, indexing="xy")
        # absorbing boundary (super-Gaussian taper)
        w = int(cfg["absorber_frac"] * self.n)
        prof = np.ones(self.n)
        ramp = np.sin(np.linspace(0, np.pi / 2, w)) ** 2
        prof[:w] = ramp; prof[-w:] = ramp[::-1]
        self.absorber = np.outer(prof, prof).astype(np.float32)

    def kz(self, n):
        return np.sqrt((n * self.k0) ** 2 - self.kt2 + 0j)

    def kernel(self, layers):
        """Propagation kernel through a list of (n, thickness_um) layers."""
        ph = np.zeros(self.kx.shape, complex)
        for n, t in layers:
            ph += self.kz(n) * t
        band = self.kt2 <= (np.pi / self.dx) ** 2            # isotropic band limit
        return (np.exp(1j * ph) * band).astype(C64)

    def crop(self, a, size, cy=None, cx=None):
        c = self.n // 2
        cy = c if cy is None else cy
        cx = c if cx is None else cx
        h = size // 2
        return a[..., cy - h:cy - h + size, cx - h:cx - h + size]


# ---------------------------------------------------------------- Lee / DMD
class LeeDMD:
    """DMD with 8-level Lee hologram. Patterns live on the full DMD-pixel grid
    (nF = decim * n); the +1 order is selected by the iris and the result is
    band-limited exactly onto the coarser simulation grid."""

    def __init__(self, g: Grid):
        cfg = g.cfg
        self.g = g
        self.ds = cfg["decim"]
        self.nF = g.n * self.ds
        self.mp = cfg["macropixel_px"]               # in DMD px
        assert self.mp % self.ds == 0
        self.ns = cfg["n_signal"]
        self.nf = cfg["ref_frame"]
        self.fc = cfg["lee_carrier"]
        nF = self.nF
        yy, xx = np.mgrid[0:nF, 0:nF]
        self.carrier_arg = (2 * np.pi * (self.fc[0] * xx + self.fc[1] * yy)).astype(np.float32)
        fmag = np.hypot(*self.fc)
        self.r_iris = cfg["iris_rel_radius"] * fmag                 # cycles / DMD px
        f = sf.fftfreq(nF)
        FX, FY = np.meshgrid(f, f, indexing="xy")
        self.iris = (np.hypot(FX, FY) <= self.r_iris)
        self.na_iris = cfg["wavelength_um"] * self.r_iris / g.d["dx_dmd"]
        assert self.r_iris < 0.5 / self.ds, "iris band exceeds simulation grid"
        self.levels = 8
        tot = (self.ns + 2 * self.nf) * self.mp
        self.x0 = nF // 2 - tot // 2
        self.sig0 = self.x0 + self.nf * self.mp
        idx = np.arange(self.ns)
        py, px = np.meshgrid(self.sig0 + idx * self.mp, self.sig0 + idx * self.mp, indexing="ij")
        self.mp_y, self.mp_x = py.ravel(), px.ravel()               # DMD px
        c = self.ns * (self.ns // 2) + self.ns // 2
        self.ref_y, self.ref_x = self.mp_y[c], self.mp_x[c]

    def binary(self, phase_map_px):
        on = np.isfinite(phase_map_px)
        ph = np.where(on, phase_map_px, 0.0)
        b = np.cos(self.carrier_arg - ph + np.pi / 8) > 0
        return (b & on).astype(np.float32)

    def to_sample(self, b):
        F = sf.fft2(b * np.exp(1j * self.carrier_arg), workers=-1) * self.iris
        n, nF = self.g.n, self.nF
        Fs = sf.fftshift(F)
        c, h = nF // 2, n // 2
        Fc = sf.ifftshift(Fs[c - h:c - h + n, c - h:c - h + n])
        return (sf.ifft2(Fc) / self.ds ** 2).astype(C64)

    def level_phase(self, q):
        return 2 * np.pi * q / self.levels

    def macropixel_field(self, q, y0=None, x0=None):
        y0 = self.ref_y if y0 is None else y0
        x0 = self.ref_x if x0 is None else x0
        pm = np.full((self.nF, self.nF), np.nan, np.float32)
        pm[y0:y0 + self.mp, x0:x0 + self.mp] = self.level_phase(q)
        return self.to_sample(self.binary(pm))

    def basis(self, energy=0.9995):
        R = np.stack([self.macropixel_field(q).ravel() for q in range(self.levels)])
        U, S, Vh = np.linalg.svd(R, full_matrices=False)
        frac = np.cumsum(S ** 2) / np.sum(S ** 2)
        J = int(np.searchsorted(frac, energy) + 1)
        coef = (U[:, :J] * S[:J]).astype(C64)
        phis = Vh[:J].reshape(J, self.g.n, self.g.n).astype(C64)
        return coef, phis, frac[:J]

    def shift_coarse(self, n):
        return ((self.mp_y[n] - self.ref_y) // self.ds, (self.mp_x[n] - self.ref_x) // self.ds)

    def reference_field(self):
        pm = np.full((self.nF, self.nF), np.nan, np.float32)
        tot = (self.ns + 2 * self.nf) * self.mp
        pm[self.x0:self.x0 + tot, self.x0:self.x0 + tot] = 0.0
        s0, s1 = self.sig0, self.sig0 + self.ns * self.mp
        pm[s0:s1, s0:s1] = np.nan
        return self.to_sample(self.binary(pm))

    def dmd_image(self, levels_vec, with_ref=True):
        """Binary DMD pattern (for display)."""
        pm = np.full((self.nF, self.nF), np.nan, np.float32)
        tot = (self.ns + 2 * self.nf) * self.mp
        if with_ref:
            pm[self.x0:self.x0 + tot, self.x0:self.x0 + tot] = 0.0
        for q, y, x in zip(levels_vec, self.mp_y, self.mp_x):
            pm[y:y + self.mp, x:x + self.mp] = self.level_phase(q)
        return self.binary(pm), (self.x0, tot)


# ---------------------------------------------------------------- medium
def rough_surface(g: Grid, rng, sigma, corr):
    w = rng.standard_normal((g.n, g.n))
    filt = np.exp(-g.kt2 * corr ** 2 / 8)
    h = sf.ifft2(sf.fft2(w) * filt).real
    return h * (sigma / h.std())


class Sandwich:
    """Input tape stack | coverslip | liquid (particles) | coverslip | output tape stack."""

    def __init__(self, g: Grid, rng):
        c = g.cfg
        self.g = g
        k0 = g.k0
        nb, na_, tb, ta = c["n_backing"], c["n_adhesive"], c["t_backing_um"], c["t_adhesive_um"]
        ng, tg = c["n_glass"], c["t_coverslip_um"]
        nl, tl = g.nl, c["t_chamber_um"]
        sig, cor = c["rough_sigma_um"], c["rough_corr_um"]

        def scr(dn):
            return np.exp(1j * k0 * dn * rough_surface(g, rng, sig, cor)).astype(C64)

        tape = [(nb, tb), (na_, ta)]
        self.chain_in = [("screen", scr(nb - 1.0))]                  # air | matte (strong)
        for i in range(c["n_tapes_in"] - 1):
            self.chain_in += [("prop", g.kernel(tape)), ("screen", scr(c["dn_inner"]))]
        self.chain_in += [("prop", g.kernel(tape + [(ng, tg), (nl, tl)]))]
        out_tape = [(na_, ta), (nb, tb)]
        self.out_first_layers = [(ng, tg)] + out_tape
        self.chain_out = []
        for i in range(c["n_tapes_out"] - 1):
            self.chain_out += [("screen", scr(c["dn_inner"])), ("prop", g.kernel(out_tape))]
        self.chain_out += [("screen", scr(nb - 1.0))]                # matte | air (strong)
        na = c["na_obj"]
        self.na_mask = (g.kt2 <= (na * k0) ** 2).astype(np.float32)
        self.k_first_out = g.kernel(self.out_first_layers)
        self.z_ref_note = "z_ref = bottom of liquid (top of lower coverslip)"

    # ---- propagation helpers (batched) ----
    def _apply(self, u, chain, spectral_input=False):
        g = self.g
        for i, (kind, op) in enumerate(chain):
            if kind == "screen":
                u = u * op
            else:
                U = u if (spectral_input and i == 0) else sf.fft2(u, axes=(-2, -1), workers=-1)
                u = sf.ifft2(U * op, axes=(-2, -1), workers=-1) * g.absorber
        return u.astype(C64)

    def to_ref_plane(self, u):
        return self._apply(u, self.chain_in)

    def ref_to_camera(self, u, spectral=False, extra_liquid_um=0.0):
        """From z_ref (real field) or from a spectrum defined at a plane
        extra_liquid_um above z_ref, through the output stack to the camera."""
        g = self.g
        k1 = self.k_first_out
        if extra_liquid_um:
            k1 = k1 * np.exp(1j * g.kz(g.nl) * extra_liquid_um).astype(C64)
        chain = [("prop", k1)] + self.chain_out
        u = self._apply(u, chain, spectral_input=spectral)
        U = sf.fft2(u, axes=(-2, -1), workers=-1) * self.na_mask
        cam = sf.ifft2(U, axes=(-2, -1), workers=-1)
        return g.crop(cam, g.cfg["cam_roi"]).astype(C64)


# ---------------------------------------------------------------- precompute
def precompute_medium(g, lee, med, coef, phis, batch=8, log=print):
    """For one medium realisation: camera fields and particle-plane overview
    fields of every (basis j, macropixel n) and of the reference pattern."""
    cfg = g.cfg
    J = phis.shape[0]
    N = lee.mp_x.size
    R = cfg["roi_part"]
    P = cfg["cam_roi"] ** 2
    cam = np.zeros((J, N, P), C64)
    ovr = np.zeros((J, N, R * R), C64)
    jobs = [(j, n) for j in range(J) for n in range(N)]
    for s in range(0, len(jobs), batch):
        chunk = jobs[s:s + batch]
        u = np.stack([np.roll(phis[j], lee.shift_coarse(n), (0, 1)) for j, n in chunk])
        uref = med.to_ref_plane(u)
        o = g.crop(uref, R).reshape(len(chunk), -1)
        c = med.ref_to_camera(uref).reshape(len(chunk), -1)
        for i, (j, n) in enumerate(chunk):
            ovr[j, n] = o[i]; cam[j, n] = c[i]
        if (s // batch) % 16 == 0:
            log(f"    precompute {s + len(chunk)}/{len(jobs)}")
    ur = med.to_ref_plane(lee.reference_field()[None])
    ref_ovr = g.crop(ur, R).reshape(-1)
    ref_cam = med.ref_to_camera(ur).reshape(-1)
    return dict(cam=cam, ovr=ovr, ref_cam=ref_cam, ref_ovr=ref_ovr)
