"""Measurement protocol (A-B-A with magnetic actuation), processing strategies
S1-S3, SVD focusing and evaluation."""
import numpy as np
from .mechanics import actuation


def strategies(TA1, TB, TA2):
    out = {"S1": TB - TA1, "S2": TB - 0.5 * (TA1 + TA2)}
    def align(T):
        return T * np.exp(-1j * np.angle(np.vdot(TA1.ravel(), T.ravel())))
    out["S3"] = align(TB) - 0.5 * (TA1 + align(TA2))
    return out


def aba(sysm, parts, disp_um=None, brownian=None, n_vec=None, log=print, null=False):
    cfg = sysm.cfg
    rng = sysm.rng
    name = parts[0]["name"]
    mech = actuation(name, cfg)
    D = mech["D"] * 1e12                                     # um^2/s
    brownian = cfg["brownian"] if brownian is None else brownian
    disp = (cfg["target_disp_um"] if disp_um is None else disp_um) * (0 if null else 1)
    t_move = 0.2 if null else mech["t_move"]
    Tacq = 4 * sysm.N / cfg["fps"]
    nbk = cfg["n_brown_blocks"]
    K = len(parts)
    pos = np.array([p["pos0"] for p in parts])
    gc = sysm.make_green_cache()

    def walk(p, dt):
        if not brownian:
            return p
        q = p.copy()
        q[:, :2] += np.sqrt(2 * D * dt) * rng.standard_normal((K, 2))
        return q

    def acquire(t0, p, psi):
        blocks = []
        dt = Tacq / nbk
        cur = walk(p, dt / 2)
        for b in range(nbk):
            blocks.append([c.copy() for c in cur])
            cur = walk(cur, dt)
        T, tend = sysm.measure_tm(t0, parts, blocks, psi, gc)
        return T, walk(cur, -0) if False else cur, tend, blocks

    gp = cfg["global_phase_rms"]
    psi = np.cumsum(np.r_[0, gp * rng.standard_normal(2)])
    t = 0.0
    TA1, pos, t, blA1 = acquire(t, pos, psi[0])
    log(f"    TM A1 done (t={t:.2f}s)")
    pos = walk(pos, t_move); pos[:, 0] += disp; t += t_move
    TB, pos, t, blB = acquire(t, pos, psi[1])
    log(f"    TM B  done (t={t:.2f}s)")
    pos = walk(pos, t_move); pos[:, 0] -= disp; t += t_move
    TA2, pos, t, blA2 = acquire(t, pos, psi[2])
    log(f"    TM A2 done (t={t:.2f}s)")
    t_disp = t + 0.05
    pos_disp = walk(pos, 0.05)
    posB = np.mean(np.array(blB), axis=0)                    # (K,3) mean position during TM B
    res = dict(TA1=TA1, TB=TB, TA2=TA2, t_disp=t_disp, pos_disp=pos_disp, posB=posB,
               mech=mech, Tacq=Tacq, t_move=t_move, gcache=gc)
    return res


def evaluate(sysm, parts, res, which=("S1", "S2", "S3"), n_vec=8):
    out = {}
    t = res["t_disp"]
    e_now = [sysm.incident(p, res["pos_disp"][k], t) for k, p in enumerate(parts)]
    e_B = [sysm.incident(p, res["posB"][k], t) for k, p in enumerate(parts)]
    ideal = [sysm.enhancement(e, sysm.ideal_levels(e)) for e in e_now]
    Ts = strategies(res["TA1"], res["TB"], res["TA2"])
    for s in which:
        U, S, Vh = np.linalg.svd(Ts[s], full_matrices=False)
        V = Vh.conj().T
        eta_now = np.zeros((n_vec, len(parts))); eta_B = np.zeros_like(eta_now)
        lev = []
        for i in range(n_vec):
            q = sysm.levels_from_vector(V[:, i])
            lev.append(q)
            for k in range(len(parts)):
                eta_now[i, k] = sysm.enhancement(e_now[k], q)
                eta_B[i, k] = sysm.enhancement(e_B[k], q)
        out[s] = dict(sv=S, eta_now=eta_now, eta_B=eta_B, levels=np.array(lev))
    out["ideal"] = np.array(ideal)
    out["ideal_levels"] = [sysm.ideal_levels(e) for e in e_now]
    return out
