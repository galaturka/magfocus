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

# ---------------------------------------------------------------- tests
po5 = S.optics_for("500nm"); po50 = S.optics_for("50nm")
for po in (po5, po50):
    f, t = po.flux_test()
    R.setdefault("tests", {})[f"flux_{po.name}"] = dict(numeric=f, theory_square_band=t)
    R.setdefault("particles", {})[po.name] = {k: (v if not isinstance(v, complex) else [v.real, v.imag])
                                             for k, v in po.opt.items()}
    R["particles"][po.name].update(legendre_L=po.K.L, n_terms=po.nb, fit_err=po.K.fit_err)
log("particle optics:", {k: round(R['particles'][k]['sigma_ext'], 6) for k in R['particles']})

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
save()

# ---------------------------------------------------------------- E0 null test
log("E0: null test (no actuation)")
parts1 = S.make_particles("500nm", [(3.0, -2.0, 1.5)])
cfg_b = S.cfg["brownian"]; S.cfg["brownian"] = False
res0 = aba(S, parts1, log=log, null=True)
S.cfg["brownian"] = cfg_b
sv_null = np.linalg.svd(res0["TB"] - res0["TA1"], compute_uv=False)
rnd = np.random.default_rng(0).standard_normal((nc * nc, S.N)) + 1j * np.random.default_rng(1).standard_normal((nc * nc, S.N))
sv_mp = np.linalg.svd(rnd, compute_uv=False)
mp_edge = sv_mp.max() / np.median(sv_mp)
R["E0"] = dict(sv_null=sv_null, mp_edge_over_median=mp_edge,
               null_max_over_median=sv_null.max() / np.median(sv_null))
log("  null sigma_max/median =", round(R["E0"]["null_max_over_median"], 3), " MP edge =", round(mp_edge, 3))
save()


def run_single(name, label):
    parts = S.make_particles(name, [(3.0, -2.0, 1.5)])
    res = aba(S, parts, log=log)
    ev = evaluate(S, parts, res, n_vec=8)
    out = {s: dict(sv=ev[s]["sv"], eta_now=ev[s]["eta_now"][:, 0], eta_B=ev[s]["eta_B"][:, 0])
           for s in ("S1", "S2", "S3")}
    out["ideal"] = ev["ideal"][0]
    out["pos_disp"] = res["pos_disp"]; out["posB"] = res["posB"]
    out["t_move"] = res["t_move"]; out["D_um2_s"] = res["mech"]["D"] * 1e12
    log(f"  {label}: ideal eta={ev['ideal'][0]:.1f}; S3 best eta_now={ev['S3']['eta_now'][:, 0].max():.1f}"
        f" (v{np.argmax(ev['S3']['eta_now'][:, 0]) + 1}); sv1/med={ev['S3']['sv'][0] / np.median(ev['S3']['sv']):.2f}")
    return parts, res, ev, out


# ---------------------------------------------------------------- E1 single 500 nm
log("E1: single 500 nm particle, static medium")
parts, res, ev, out = run_single("500nm", "E1 500nm")
R["E1"] = out; save()
k_best = int(np.argmax(ev["S3"]["eta_now"][:, 0]))
lev_f = ev["S3"]["levels"][k_best]
lev_i = ev["ideal_levels"][0]
rng = np.random.default_rng(7)
lev_r = rng.integers(0, 8, S.N)
h = res["pos_disp"][0][2]
t = res["t_disp"]
P0 = res["pos_disp"][0]
Ir = S.plane_image(lev_r, t, h); If = S.plane_image(lev_f, t, h); Ii = S.plane_image(lev_i, t, h)
vmax = max(If.max(), Ii.max())
mk = [(P0[0], P0[1])]
plots.fig_focus([
    dict(I=Ir, extent=ext_p, title="particle plane: random DMD pattern", marks=mk),
    dict(I=If, extent=ext_p, title=f"focus from SVD (S3, v{k_best + 1})", marks=mk, vmax=vmax),
    dict(I=Ii, extent=ext_p, title="ideal phase conjugation (ground truth)", marks=mk, vmax=vmax),
    dict(I=If, extent=ext_p, title="zoom: SVD focus", marks=mk, lim=(-12, 12)),
], os.path.join(OUT, "fig2_particle_plane_focus.png"),
    "Light delivered to the particle plane inside the sandwich (simulation ground truth)")
gc = res["gcache"]
pos_now = [res["pos_disp"][0]]
Cr = S.camera_image(lev_r, t, parts, pos_now, gc)
Cf = S.camera_image(lev_f, t, parts, pos_now, gc)
Cref = S.camera_image(lev_r, t, parts, pos_now, gc, ref_on=True)
R["E1"]["speckle_contrast_camera"] = float(Cr.std() / Cr.mean())
R["E1"]["eta_map_peak_ratio"] = float(If.max() / Ir.mean())
plots.fig_focus([
    dict(I=Cr, extent=ext_c, title="camera: random pattern"),
    dict(I=Cf, extent=ext_c, title="camera: SVD focus pattern"),
    dict(I=Cref, extent=ext_c, title="camera: random + reference (TM frame)"),
], os.path.join(OUT, "fig3_camera_images.png"),
    "Camera images behind the output tape stack (speckle; the focus is hidden by the output scatterer)")
plots.fig_setup(lee, g, lev_f, cfg, os.path.join(OUT, "fig1_setup_lee.png"))
save()

# ---------------------------------------------------------------- E1b single 50 nm
log("E1b: single 50 nm particle")
parts50, res50, ev50, out50 = run_single("50nm", "E1b 50nm")
R["E1b"] = out50; save()
plots.fig_sv([("null (no actuation)", sv_null, "k.-"),
              ("500 nm, S3", ev["S3"]["sv"], "o-"),
              ("50 nm, S3", ev50["S3"]["sv"], "s-")],
             os.path.join(OUT, "fig4_singular_values_single.png"), mp=mp_edge)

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
