import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
"""v1 simulation run: sandwich BPM model, 500 nm (and 50 nm) micromod particles,
671 nm, DMD + Lee hologram, Hadamard/4-step TM, A-B-A magnetic actuation,
strategies S1-S3, SVD focusing, drift and viscosity sweeps."""
import json, time, os, sys
import numpy as np
from magfocus.config import CFG, derived
from magfocus.system import System
from magfocus.protocol import aba, evaluate, strategies
from magfocus.mechanics import actuation
from magfocus import plots

OUT = sys.argv[1] if len(sys.argv) > 1 else "results_v1"
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "w")
T0 = time.time()


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


R = {}


def save():
    def conv(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, complex): return [o.real, o.imag]
        raise TypeError(type(o))
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), default=conv, indent=1)


cfg = dict(CFG)
cfg["cache_file"] = os.path.join(OUT, "media_cache.pkl")
STAGES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["E0", "E1", "E1b", "E2", "E3", "E4"]
if os.path.exists(os.path.join(OUT, "results.json")):
    R_prev = json.load(open(os.path.join(OUT, "results.json")))
else:
    R_prev = {}
d = derived(cfg)
log("dx =", round(d["dx"], 4), "um, domain =", round(d["L"], 1), "um, n_liquid =", round(d["n_liquid"], 4))
S = System(cfg, log=log)
g, lee = S.g, S.lee
R["setup"] = dict(dx_um=g.dx, L_um=g.L, N_modes=S.N, J=int(S.coef.shape[1]), iris_NA=lee.na_iris,
                  macropixel_um=cfg["macropixel_px"] * d["dx_dmd"],
                  illum_signal_um=cfg["n_signal"] * cfg["macropixel_px"] * d["dx_dmd"],
                  T_acq_s=4 * S.N / cfg["fps"])
Rr = cfg["roi_part"]; off = g.n // 2 - Rr // 2
ext_p = [(0 + off - g.n // 2 - 0.5) * g.dx, (Rr + off - g.n // 2 - 0.5) * g.dx] * 2
nc = cfg["cam_roi"]
ext_c = [-nc / 2 * g.dx, nc / 2 * g.dx] * 2


R.update(R_prev)
sv_null = np.array(R["E0"]["sv_null"]); mp_edge = R["E0"]["mp_edge_over_median"]
class _E: pass
ev = {"S3": {"sv": np.array(R["E1"]["S3"]["sv"])}}
# ---------------------------------------------------------------- mechanics table
ws = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9])
mt = {"w": ws}
for name in ("500nm", "50nm"):
    rows = [actuation(name, cfg, w=w) for w in ws]
    mt[name] = dict(t_move=np.array([r["t_move"] for r in rows]),
                    brown_1s=np.array([np.sqrt(2 * r["D"] * 1.0) * 1e6 for r in rows]),
                    control=np.array([r["control_ratio"] for r in rows]),
                    v_um_s=np.array([r["v"] * 1e6 for r in rows]),
                    D_um2_s=np.array([r["D"] * 1e12 for r in rows]),
                    F_N=rows[0]["F"], moment_Am2=rows[0]["moment"], B_T=rows[0]["B"],
                    dBdz_T_m=rows[0]["dBdz"], h_grav_um=rows[4]["h_grav"] * 1e6)
R["mechanics"] = mt

# ---------------------------------------------------------------- E2 multi-particle
log("E2: four 500 nm particles")
posK = [(-9.0, -7.0, 1.0), (8.0, -8.0, 2.0), (-7.0, 9.0, 1.5), (9.0, 7.0, 0.8)]
partsK = S.make_particles("500nm", posK)
resK = aba(S, partsK, log=log)
evK = evaluate(S, partsK, resK, which=("S3",), n_vec=10)
R["E2"] = dict(positions=np.array(posK), sv=evK["S3"]["sv"], eta_now=evK["S3"]["eta_now"],
               eta_B=evK["S3"]["eta_B"], ideal=evK["ideal"])
imgs = [S.plane_image(evK["S3"]["levels"][i], resK["t_disp"], 1.3) for i in range(8)]
marks = [(p[0], p[1]) for p in resK["pos_disp"]]
plots.fig_selectivity(evK["S3"]["eta_now"], evK["S3"]["eta_B"], evK["ideal"], imgs, ext_p, marks,
                      os.path.join(OUT, "fig5_multi_particle_selectivity.png"))
plots.fig_sv([("null", sv_null, "k.-"), ("1 particle", ev["S3"]["sv"], "o-"),
              ("4 particles", evK["S3"]["sv"], "^-")],
             os.path.join(OUT, "fig4b_singular_values_multi.png"), mp=mp_edge)
log("  E2 best eta/ideal per particle:", np.round((evK["S3"]["eta_now"] / evK["ideal"][None]).max(0), 2))
save()

# ---------------------------------------------------------------- E3 drift sweep
log("E3: drift sweep (single 500 nm)")
xs = np.array([0.003, 0.01, 0.03, 0.1, 0.3])
Tacq = 4 * S.N / cfg["fps"]
S.cfg["global_phase_rms"] = 0.2
E3 = {s: [] for s in ("S1", "S2", "S3")}
for x in xs:
    S.cfg["tau_c_s"] = Tacq / x
    parts = S.make_particles("500nm", [(3.0, -2.0, 1.5)])
    r_ = aba(S, parts, log=lambda *a: None)
    e_ = evaluate(S, parts, r_, n_vec=6)
    for s in E3:
        E3[s].append(e_[s]["eta_now"][:, 0].max() / e_["ideal"][0])
    log(f"  Tacq/tau={x}: " + ", ".join(f"{s}={E3[s][-1]:.2f}" for s in E3))
S.cfg["tau_c_s"] = 1e9; S.cfg["global_phase_rms"] = 0.0
R["E3"] = dict(x=xs, **{s: np.array(v) for s, v in E3.items()})
plots.fig_drift(xs, [(s, np.array(E3[s]), st) for s, st in (("S1", "o-"), ("S2", "s-"), ("S3", "^-"))],
                os.path.join(OUT, "fig6_drift.png"), "T_acq / τ_c  (medium decorrelation; +0.2 rad global phase drift)")
save()

# ---------------------------------------------------------------- E4 viscosity sweep
log("E4: viscosity sweep (Brownian motion + actuation time), single 500 nm")
wv = np.array([0.0, 0.5, 0.7, 0.85])
E4 = {"S2": [], "S3": []}
for w in wv:
    S.cfg["glycerol_w"] = w
    parts = S.make_particles("500nm", [(3.0, -2.0, 1.5)])
    r_ = aba(S, parts, log=lambda *a: None)
    e_ = evaluate(S, parts, r_, which=("S2", "S3"), n_vec=6)
    for s in E4:
        E4[s].append(e_[s]["eta_now"][:, 0].max() / e_["ideal"][0])
    log(f"  glycerol={w}: S3={E4['S3'][-1]:.2f}  (t_move={r_['t_move']:.2f}s, D={r_['mech']['D']*1e12:.3f} um2/s)")
S.cfg["glycerol_w"] = cfg["glycerol_w"]
R["E4"] = dict(w=wv, **{s: np.array(v) for s, v in E4.items()})
plots.fig_mechanics(mt, dict(w=wv, curves=[("S2", np.array(E4["S2"]), "s-"), ("S3", np.array(E4["S3"]), "^-")]),
                    os.path.join(OUT, "fig7_mechanics_viscosity.png"))
save()
log("DONE")
