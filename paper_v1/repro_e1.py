import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import json, numpy as np, time
from magfocus.config import CFG
from magfocus.system import System
from magfocus.protocol import aba, evaluate
T0=time.time()
R = json.load(open("results_v1/results.json"))
cfg = dict(CFG); cfg["cache_file"] = "results_v1/media_cache.pkl"
S = System(cfg, log=lambda *a: None)
S.optics_for("500nm"); S.optics_for("50nm")
# E0 exactly as in run_v1 (consumes the same random numbers)
parts1 = S.make_particles("500nm", [(3.0, -2.0, 1.5)])
S.cfg["brownian"] = False
res0 = aba(S, parts1, log=lambda *a: None, null=True)
S.cfg["brownian"] = True
sv0 = np.linalg.svd(res0["TB"] - res0["TA1"], compute_uv=False)
print("E0 match:", np.allclose(sv0[:5], np.array(R["E0"]["sv_null"])[:5], rtol=1e-4), time.time()-T0, flush=True)
# E1
parts = S.make_particles("500nm", [(3.0, -2.0, 1.5)])
res = aba(S, parts, log=lambda *a: None)
ev = evaluate(S, parts, res, n_vec=8)
print("E1 eta_now S3:", np.round(ev["S3"]["eta_now"][:2, 0], 2), "stored:", np.round(R["E1"]["S3"]["eta_now"][:2], 2), flush=True)
k = int(np.argmax(ev["S3"]["eta_now"][:, 0]))
t = res["t_disp"]; h = res["pos_disp"][0][2]
lev_r = np.random.default_rng(7).integers(0, 8, S.N)
Ir = S.plane_image(lev_r, t, h); If = S.plane_image(ev["S3"]["levels"][k], t, h)
g = S.g; Rr = cfg["roi_part"]; off = g.n // 2 - Rr // 2
ext = [(off - g.n // 2 - 0.5) * g.dx, (Rr + off - g.n // 2 - 0.5) * g.dx] * 2
np.savez("results_v1/e1_images.npz", Ir=Ir, If=If, ext=ext, posA=res["pos_disp"][0], posB=res["posB"][0], k=k)
print("saved", time.time()-T0)
