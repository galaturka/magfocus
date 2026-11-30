import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
"""Stage 3: drift sweep over the physically relevant range + criterion check + fig1."""
import json, os, sys, time
import numpy as np
from magfocus.config import CFG
from magfocus.system import System
from magfocus.protocol import aba, evaluate
from magfocus import plots
OUT = "results_v1"
T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
R = json.load(open(os.path.join(OUT, "results.json")))
cfg = dict(CFG); cfg["cache_file"] = os.path.join(OUT, "media_cache.pkl")
S = System(cfg, log=log)
# fig1 with an ideal focus pattern
parts = S.make_particles("500nm", [(3.0, -2.0, 1.5)])
e = S.incident(parts[0], parts[0]["pos0"], 0.0)
plots.fig_setup(S.lee, S.g, S.ideal_levels(e), cfg, os.path.join(OUT, "fig1_setup_lee.png"))
# particle signal energy fraction (noise-free, static, no Brownian)
S.cfg.update(noise=False, brownian=False); S.exposure = None
r = aba(S, parts, log=lambda *a: None)
d_tot = r["TB"] - r["TA1"]
beta = float(np.linalg.norm(d_tot) ** 2 / np.linalg.norm(r["TA1"]) ** 2)
S.cfg["ref_particle_scatter"] = False; S.exposure = None
r2 = aba(S, parts, log=lambda *a: None)
beta_p = float(np.linalg.norm(r2["TB"] - r2["TA1"]) ** 2 / np.linalg.norm(r2["TA1"]) ** 2)
S.cfg.update(noise=True, brownian=True, ref_particle_scatter=True); S.exposure = None
log("beta (with ref scatter) =", beta, " beta (particle only) =", beta_p)
R["criterion"] = dict(beta_total=beta, beta_particle=beta_p, N=S.N,
                      eps_star_estimate=S.N * beta_p / 2)
# drift sweep
Tacq = 4 * S.N / cfg["fps"]
xs = np.array([1e-5, 1e-4, 3e-4, 1e-3, 3e-3])
S.cfg["global_phase_rms"] = 0.2
E3 = {s: [] for s in ("S1", "S2", "S3")}
eps = []
for x in xs:
    S.cfg["tau_c_s"] = Tacq / x
    parts = S.make_particles("500nm", [(3.0, -2.0, 1.5)])
    r_ = aba(S, parts, log=lambda *a: None)
    e_ = evaluate(S, parts, r_, n_vec=6)
    for s in E3:
        E3[s].append(e_[s]["eta_now"][:, 0].max() / e_["ideal"][0])
    tB = r_["t_disp"] / 2
    eps.append(1 - np.exp(-2 * tB / S.cfg["tau_c_s"]))
    log(f"Tacq/tau={x:g}: eps(A1->B)~{eps[-1]:.2e} " + ", ".join(f"{s}={E3[s][-1]:.2f}" for s in E3))
R["E3"] = dict(x=xs, eps=np.array(eps), **{s: np.array(v) for s, v in E3.items()},
               note="sweep 1: Tacq/tau in [0.003,0.3] -> all strategies < 0.1 (criterion violated)")
plots.fig_drift(xs, [(s, np.array(E3[s]), st) for s, st in (("S1", "o-"), ("S2", "s-"), ("S3", "^-"))],
                os.path.join(OUT, "fig6_drift.png"),
                "T_acq / τ_c  (medium decorrelation, + 0.2 rad global phase drift)")
def conv(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    raise TypeError(type(o))
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), default=conv, indent=1)
log("DONE")
