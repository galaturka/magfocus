"""Run the full magfocus simulation (all experiments) in one go.

    python run_all.py --out results --seeds 5        # full run (1 CPU: ~1 h with 5 seeds)
    python run_all.py --out results_quick --quick     # smoke test (~3 min)

Experiments
  E0  null test: two TMs without actuation (noise floor)
  E1  single 500 nm particle, static medium
  E1b single 50 nm particle, static medium
  E2  four 500 nm particles (multi-particle selectivity)
  E3  drift sweep (medium decorrelation + 0.2 rad global phase drift), strategies S1-S3
  E4  viscosity sweep (glycerol fraction; mechanics only, optical index fixed)

Note: the exact scripts that produced the ICAME 2026 short paper are kept in paper_v1/.
This script draws its random numbers in a different order, so single-realisation
numbers differ from the paper while their statistics agree.
"""
import argparse, json, os, time
import numpy as np
from magfocus.config import CFG, derived
from magfocus.system import System
from magfocus.protocol import aba, evaluate
from magfocus.mechanics import actuation
from magfocus import plots

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results")
ap.add_argument("--seeds", type=int, default=1, help="realisations per point in E3/E4")
ap.add_argument("--quick", action="store_true", help="tiny configuration for a smoke test")
ap.add_argument("--stages", default="E0,E1,E1b,E2,E3,E4")
args = ap.parse_args()
OUT = args.out; os.makedirs(OUT, exist_ok=True)
STAGES = args.stages.split(",")
T0 = time.time()
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def conv(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, complex): return [o.real, o.imag]
    raise TypeError(type(o))


RPATH = os.path.join(OUT, "results.json")
R = json.load(open(RPATH)) if os.path.exists(RPATH) else {}
save = lambda: json.dump(R, open(RPATH, "w"), default=conv, indent=1)

cfg = dict(CFG)
cfg["cache_file"] = os.path.join(OUT, "media_cache.pkl")
if args.quick:
    cfg.update(n_signal=4, cam_roi=64, roi_part=128)
d = derived(cfg)
log("config:", "quick" if args.quick else "full", "N =", cfg["n_signal"] ** 2, "dx =", round(d["dx"], 4))
S = System(cfg, log=log)
g = S.g
Rr = cfg["roi_part"]; off = g.n // 2 - Rr // 2
ext_p = [(off - g.n // 2 - 0.5) * g.dx, (Rr + off - g.n // 2 - 0.5) * g.dx] * 2
nc = cfg["cam_roi"]; ext_c = [-nc / 2 * g.dx, nc / 2 * g.dx] * 2
P1 = [(3.0, -2.0, 1.5)]
a500 = S.optics_for("500nm").opt["a_um"]
R["setup"] = dict(N_modes=S.N, dx_um=g.dx, L_um=g.L, iris_NA=S.lee.na_iris, T_acq_s=4 * S.N / cfg["fps"],
                  quick=args.quick)
for po in (S.optics_for("500nm"), S.optics_for("50nm")):
    f, t = po.flux_test()
    R.setdefault("particles", {})[po.name] = dict(sigma_ext=po.opt["sigma_ext"], sigma_sca=po.opt["sigma_sca"],
                                                 sigma_abs=po.opt["sigma_abs"], x=po.opt["x"],
                                                 n_particle=[po.opt["n_particle"].real, po.opt["n_particle"].imag],
                                                 flux_numeric=f, flux_theory=t, legendre_L=po.K.L)
ws = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9]); mt = {"w": ws}
for name in ("500nm", "50nm"):
    rows = [actuation(name, cfg, w=w) for w in ws]
    mt[name] = dict(t_move=[r["t_move"] for r in rows], brown_1s=[np.sqrt(2 * r["D"]) * 1e6 for r in rows],
                    control=[r["control_ratio"] for r in rows], D_um2_s=[r["D"] * 1e12 for r in rows],
                    F_N=rows[0]["F"])
R["mechanics"] = mt; save()


def single(name):
    parts = S.make_particles(name, P1)
    res = aba(S, parts, log=lambda *a: None)
    ev = evaluate(S, parts, res, n_vec=8)
    return parts, res, ev


def best(ev, s="S3"):
    return float(ev[s]["eta_now"][:, 0].max() / ev["ideal"][0])


if "E0" in STAGES:
    log("E0 null test")
    parts = S.make_particles("500nm", P1)
    S.cfg["brownian"] = False
    r0 = aba(S, parts, log=lambda *a: None, null=True)
    S.cfg["brownian"] = True
    sv = np.linalg.svd(r0["TB"] - r0["TA1"], compute_uv=False)
    rnd = np.random.default_rng(0)
    M = rnd.standard_normal((nc * nc, S.N)) + 1j * rnd.standard_normal((nc * nc, S.N))
    smp = np.linalg.svd(M, compute_uv=False)
    R["E0"] = dict(sv_null=sv, mp_edge_over_median=smp.max() / np.median(smp)); save()

if "E1" in STAGES:
    log("E1 single 500 nm particle")
    parts, res, ev = single("500nm")
    R["E1"] = {s: dict(sv=ev[s]["sv"], eta_now=ev[s]["eta_now"][:, 0], eta_B=ev[s]["eta_B"][:, 0]) for s in ("S1", "S2", "S3")}
    R["E1"].update(ideal=ev["ideal"][0], pos_disp=res["pos_disp"], posB=res["posB"]); save()
    k = int(np.argmax(ev["S3"]["eta_now"][:, 0])); t = res["t_disp"]; h = res["pos_disp"][0][2]
    lev_r = np.random.default_rng(7).integers(0, 8, S.N)
    Ir = S.plane_image(lev_r, t, h); If = S.plane_image(ev["S3"]["levels"][k], t, h)
    A, B = res["pos_disp"][0], res["posB"][0]
    np.savez(os.path.join(OUT, "e1_images.npz"), Ir=Ir, If=If, ext=ext_p, posA=A, posB=B, k=k)
    plots.fig_focus([dict(I=Ir, extent=ext_p, title="random pattern", marks=[A[:2]], mrad=a500),
                     dict(I=If, extent=ext_p, title=f"SVD focus (S3, v{k + 1})", marks=[A[:2], B[:2]], mrad=a500,
                          lim=(-6, 10))],
                    os.path.join(OUT, "E1_particle_plane.png"), "Particle plane (markers at true particle size)")
    gc = res["gcache"]
    Cr = S.camera_image(lev_r, t, parts, [A], gc)
    plots.fig_focus([dict(I=Cr, extent=ext_c, title="camera: random pattern")], os.path.join(OUT, "E1_camera.png"),
                    "Camera behind the output tape stack")
    log(f"  eta/ideal = {best(ev):.2f}")

if "E1b" in STAGES:
    log("E1b single 50 nm particle")
    _, _, ev = single("50nm")
    R["E1b"] = dict(sv=ev["S3"]["sv"], eta_best=float(ev["S3"]["eta_now"][:, 0].max()), ideal=ev["ideal"][0]); save()

if "E2" in STAGES:
    log("E2 four 500 nm particles")
    posK = [(-9.0, -7.0, 1.0), (8.0, -8.0, 2.0), (-7.0, 9.0, 1.5), (9.0, 7.0, 0.8)]
    parts = S.make_particles("500nm", posK)
    res = aba(S, parts, log=lambda *a: None)
    ev = evaluate(S, parts, res, which=("S3",), n_vec=10)
    R["E2"] = dict(positions=posK, sv=ev["S3"]["sv"], eta_now=ev["S3"]["eta_now"], eta_B=ev["S3"]["eta_B"],
                   ideal=ev["ideal"]); save()
    imgs = [S.plane_image(ev["S3"]["levels"][i], res["t_disp"], 1.3) for i in range(8)]
    plots.fig_selectivity(ev["S3"]["eta_now"], ev["S3"]["eta_B"], ev["ideal"], imgs, ext_p,
                          [(p[0], p[1]) for p in res["pos_disp"]], os.path.join(OUT, "E2_selectivity.png"))

if "E3" in STAGES:
    log("E3 drift sweep")
    xs = np.array([1e-4, 1e-3, 3e-3]) if args.quick else np.array([1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    Tacq = 4 * S.N / cfg["fps"]; S.cfg["global_phase_rms"] = 0.2
    E3 = {s: np.zeros((len(xs), args.seeds)) for s in ("S1", "S2", "S3")}
    for i, x in enumerate(xs):
        S.cfg["tau_c_s"] = Tacq / x
        for k in range(args.seeds):
            S.rng = np.random.default_rng(1000 + 17 * i + k)
            parts, res, ev = single("500nm")
            for s in E3: E3[s][i, k] = best(ev, s)
        log(f"  Tacq/tau={x:g}: " + ", ".join(f"{s}={E3[s][i].mean():.2f}" for s in E3))
    S.cfg["tau_c_s"] = 1e9; S.cfg["global_phase_rms"] = 0.0
    R["E3"] = dict(x=xs, **E3); save()
    plots.fig_drift(xs, [(s, E3[s].mean(1), st) for s, st in (("S1", "o-"), ("S2", "s-"), ("S3", "^-"))],
                    os.path.join(OUT, "E3_drift.png"), f"T_acq / τ_c   (mean of {args.seeds} realisation(s))")

if "E4" in STAGES:
    log("E4 viscosity sweep")
    wv = np.array([0.0, 0.7]) if args.quick else np.array([0.0, 0.5, 0.7, 0.85])
    E4 = np.zeros((len(wv), args.seeds))
    for i, w in enumerate(wv):
        S.cfg["glycerol_w"] = w
        for k in range(args.seeds):
            S.rng = np.random.default_rng(2000 + 17 * i + k)
            _, _, ev = single("500nm")
            E4[i, k] = best(ev)
        log(f"  glycerol={w}: S3={E4[i].mean():.2f}")
    S.cfg["glycerol_w"] = cfg["glycerol_w"]
    R["E4"] = dict(w=wv, S3=E4); save()
    plots.fig_mechanics({"w": ws, "500nm": {k: np.array(v) for k, v in mt["500nm"].items() if k != "F_N"},
                         "50nm": {k: np.array(v) for k, v in mt["50nm"].items() if k != "F_N"}},
                        dict(w=wv, curves=[("S3", E4.mean(1), "^-")]), os.path.join(OUT, "E4_mechanics_viscosity.png"))
log("done")
