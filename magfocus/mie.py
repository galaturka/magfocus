"""Mie scattering (Bohren & Huffman algorithm), effective-medium index of the
dextran/iron-oxide composite and a separable scalar scattering kernel."""
import numpy as np
from math import factorial
from scipy.special import lpmv, eval_legendre
from .config import OPTICAL, PARTICLES


def _pi_tau(nmax, mu):
    """Angular functions pi_n, tau_n (n=1..nmax)."""
    pi = np.zeros((nmax + 1, mu.size)); tau = np.zeros_like(pi)
    pi[1] = 1.0; tau[1] = mu
    if nmax >= 2:
        pi[2] = 3 * mu; tau[2] = 2 * mu * pi[2] - 3 * pi[1]
    for n in range(3, nmax + 1):
        pi[n] = ((2 * n - 1) / (n - 1)) * mu * pi[n - 1] - (n / (n - 1)) * pi[n - 2]
        tau[n] = n * mu * pi[n] - (n + 1) * pi[n - 1]
    return pi, tau


def mie(x, m, mu):
    """Clean Mie implementation (used everywhere). Returns S1,S2,Qext,Qsca,Qabs."""
    mu = np.atleast_1d(np.asarray(mu, float))
    nstop = int(x + 4 * x ** (1 / 3) + 2)
    y = m * x
    nmx = int(max(nstop, abs(y)) + 15)
    D = np.zeros(nmx + 1, complex)
    for n in range(nmx, 0, -1):
        D[n - 1] = n / y - 1 / (D[n] + n / y)
    psi0, psi1 = np.cos(x), np.sin(x)
    chi0, chi1 = -np.sin(x), np.cos(x)
    xi1 = psi1 - 1j * chi1
    a = np.zeros(nstop + 1, complex); b = np.zeros(nstop + 1, complex)
    for n in range(1, nstop + 1):
        psi = (2 * n - 1) * psi1 / x - psi0
        chi = (2 * n - 1) * chi1 / x - chi0
        xi = psi - 1j * chi
        a[n] = ((D[n] / m + n / x) * psi - psi1) / ((D[n] / m + n / x) * xi - xi1)
        b[n] = ((m * D[n] + n / x) * psi - psi1) / ((m * D[n] + n / x) * xi - xi1)
        psi0, psi1 = psi1, psi
        chi0, chi1 = chi1, chi
        xi1 = psi1 - 1j * chi1
    n = np.arange(1, nstop + 1)
    qsca = 2 / x ** 2 * np.sum((2 * n + 1) * (abs(a[1:]) ** 2 + abs(b[1:]) ** 2))
    qext = 2 / x ** 2 * np.sum((2 * n + 1) * (a[1:] + b[1:]).real)
    pi, tau = _pi_tau(nstop, mu)
    fn = ((2 * n + 1) / (n * (n + 1)))[:, None]
    S1 = np.sum(fn * (a[1:, None] * pi[1:] + b[1:, None] * tau[1:]), 0)
    S2 = np.sum(fn * (a[1:, None] * tau[1:] + b[1:, None] * pi[1:]), 0)
    return S1, S2, qext, qsca, qext - qsca


def maxwell_garnett(n_incl, n_host, f):
    ei, eh = n_incl ** 2, n_host ** 2
    e = eh * (ei + 2 * eh + 2 * f * (ei - eh)) / (ei + 2 * eh - f * (ei - eh))
    return np.sqrt(e)


def particle_optics(name, wavelength_um, n_medium):
    """Effective index and Mie cross sections of a micromod particle."""
    p = PARTICLES[name]
    rho_m, rho_d = OPTICAL["rho_magnetite"], OPTICAL["rho_dextran"]
    f = (p["density"] - rho_d) / (rho_m - rho_d)          # magnetite volume fraction
    n_p = maxwell_garnett(OPTICAL["n_magnetite"], OPTICAL["n_dextran"], f)
    a = p["d_nm"] * 1e-3 / 2
    k = 2 * np.pi * n_medium / wavelength_um
    x = k * a
    m = n_p / n_medium
    _, _, qe, qs, qa = mie(x, m, [1.0])
    G = np.pi * a ** 2
    return dict(volfrac=f, n_particle=n_p, x=x, m=m, a_um=a,
                sigma_ext=qe * G, sigma_sca=qs * G, sigma_abs=qa * G,
                Qext=qe, Qsca=qs, Qabs=qa)


class ScalarKernel:
    """Scalar scattering amplitude S(mu) = (S1+S2)/2 expanded in Legendre
    polynomials and factorised with the addition theorem:
        S(k_out . k_in) = sum_b s_b B_b(k_out) B_b(k_in)."""

    def __init__(self, x, m, mu_min, lmax=8, tol=0.02):
        mu = np.linspace(mu_min, 1, 600)
        S1, S2, qe, qs, qa = mie(x, m, mu)
        S = 0.5 * (S1 + S2)
        self.mu, self.S = mu, S
        best = None
        for L in range(0, lmax + 1):
            A = np.stack([eval_legendre(l, mu) for l in range(L + 1)], 1)
            c, *_ = np.linalg.lstsq(A, S, rcond=None)
            err = np.linalg.norm(A @ c - S) / np.linalg.norm(S)
            best = (L, c, err)
            if err < tol:
                break
        self.L, self.c, self.fit_err = best
        self.terms = []                     # (l, m, kind, norm)
        for l in range(self.L + 1):
            for mm in range(l + 1):
                eps = 1.0 if mm == 0 else 2.0
                nrm = np.sqrt(eps * factorial(l - mm) / factorial(l + mm))
                self.terms.append((l, mm, "c", nrm))
                if mm > 0:
                    self.terms.append((l, mm, "s", nrm))
        self.s_b = np.array([self.c[t[0]] for t in self.terms])
        self.nb = len(self.terms)

    def basis(self, cos_t, phi):
        """B_b evaluated at directions (arrays). Returns (nb, ...) float32."""
        out = np.empty((self.nb,) + cos_t.shape, np.float32)
        cache = {}
        for i, (l, mm, kind, nrm) in enumerate(self.terms):
            key = (l, mm)
            if key not in cache:
                cache[key] = lpmv(mm, l, np.clip(cos_t, -1, 1))
            ang = np.cos(mm * phi) if kind == "c" else np.sin(mm * phi)
            out[i] = nrm * cache[key] * ang
        return out
