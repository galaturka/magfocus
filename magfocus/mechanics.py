"""Magnetic actuation, hydrodynamics and Brownian motion of the particles."""
import numpy as np
from .config import PARTICLES

KB = 1.380649e-23
MU0 = 4e-7 * np.pi


def viscosity_glycerol_water(w, T_C):
    """Cheng (2008) correlation, Pa s. w: glycerol mass fraction."""
    T = T_C
    mu_w = 1.790 * np.exp((-1230 - T) * T / (36100 + 360 * T))
    mu_g = 12100 * np.exp((-1233 + T) * T / (9900 + 70 * T))
    a = 0.705 - 0.0017 * T
    b = (4.9 + 0.036 * T) * a ** 2.5
    alpha = 1 - w + (a * b * w * (1 - w)) / (a * w + b * (1 - w))
    return 1e-3 * mu_w ** alpha * mu_g ** (1 - alpha)


def density_glycerol_water(w):
    return 1.0 / ((1 - w) / 998.0 + w / 1261.0)


def magnet_axial(z, R, Lm, Br):
    """B (T) on the axis of a cylindrical magnet, z from its face (m)."""
    return Br / 2 * ((z + Lm) / np.sqrt((z + Lm) ** 2 + R ** 2) - z / np.sqrt(z ** 2 + R ** 2))


def particle_moment_params(name):
    p = PARTICLES[name]
    a = p["d_nm"] * 1e-9 / 2
    V = 4 / 3 * np.pi * a ** 3
    m_part = p["solid_mg_ml"] * 1e-6 / p["per_ml"]          # kg per particle
    if "iron_mg_ml" in p:
        m_fe = p["iron_mg_ml"] * 1e-6 / p["per_ml"]
    else:
        m_fe = p["iron_frac"] * m_part
    ms = p["Ms"] * m_fe                                       # A m^2 (saturation)
    ratio = p["M80"] / p["Ms"]                                # Langevin fit L(80/H0)=ratio
    xs = np.linspace(0.01, 200, 200000)
    Lx = 1 / np.tanh(xs) - 1 / xs
    H0 = 80e3 / xs[np.argmin(abs(Lx - ratio))]
    return dict(a=a, V=V, m_part=m_part, m_fe=m_fe, m_sat=ms, H0=H0,
                rho=p["density"], mass_check=m_part / V)


def moment(H, pp):
    x = np.maximum(H / pp["H0"], 1e-9)
    return pp["m_sat"] * (1 / np.tanh(x) - 1 / x)


def wall_factor_parallel(a, h):
    """Faxen correction for motion parallel to a wall (h = centre height)."""
    r = a / h
    return 1 / (1 - 9 / 16 * r + 1 / 8 * r ** 3 - 45 / 256 * r ** 4 - 1 / 16 * r ** 5)


def actuation(name, cfg, w=None, dist_mm=None, gap_nm=50.0):
    """Force, velocity, diffusion and controllability for one particle type."""
    w = cfg["glycerol_w"] if w is None else w
    dist = (cfg["magnet_dist_mm"] if dist_mm is None else dist_mm) * 1e-3
    pp = particle_moment_params(name)
    R, Lm, Br = cfg["magnet_R_mm"] * 1e-3, cfg["magnet_L_mm"] * 1e-3, cfg["magnet_Br_T"]
    B = magnet_axial(dist, R, Lm, Br)
    dz = 1e-6
    dBdz = (magnet_axial(dist + dz, R, Lm, Br) - magnet_axial(dist - dz, R, Lm, Br)) / (2 * dz)
    H = B / MU0
    m = moment(H, pp)
    F = m * abs(dBdz)
    eta = viscosity_glycerol_water(w, cfg["temperature_C"])
    T = cfg["temperature_C"] + 273.15
    a = pp["a"]
    fw = wall_factor_parallel(a, a + gap_nm * 1e-9)
    gamma = 6 * np.pi * eta * a * fw
    v = F / gamma
    D = KB * T / gamma
    drho = pp["rho"] - density_glycerol_water(w)
    h_grav = KB * T / (drho * pp["V"] * 9.81)
    disp = cfg["target_disp_um"] * 1e-6
    t_move = disp / v
    brown_rms_move = np.sqrt(2 * D * t_move)                # 1D rms during the move
    return dict(B=B, dBdz=dBdz, H=H, moment=m, F=F, eta=eta, wall=fw, gamma=gamma,
                v=v, D=D, h_grav=h_grav, t_move=t_move, brown_rms_move=brown_rms_move,
                control_ratio=disp / brown_rms_move, **pp)
