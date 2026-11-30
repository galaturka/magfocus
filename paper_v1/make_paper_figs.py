import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image
from magfocus.config import CFG
from magfocus.optics import Grid, LeeDMD
from magfocus.plots import sandwich_schematic
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "DejaVu Sans"})
os.makedirs("paperfig", exist_ok=True)
R = json.load(open("results_v1/results.json"))
W = 7.2

# ---------------- Fig 1: Lee pattern, Fourier plane, sandwich
g = Grid(CFG); lee = LeeDMD(g)
lev = np.random.default_rng(3).integers(0, 8, lee.mp_x.size)
b, (x0, tot) = lee.dmd_image(lev)
fig, ax = plt.subplots(1, 3, figsize=(W, 2.15), gridspec_kw=dict(width_ratios=[1, 1.15, 1.25]))
c0 = x0 + tot // 2
ax[0].imshow(b[c0 - 40:c0 + 40, c0 - 40:c0 + 40], cmap="gray", interpolation="nearest")
ax[0].set_title("(a) DMD Lee pattern (80×80 px)"); ax[0].set_xticks([]); ax[0].set_yticks([])
F = np.fft.fftshift(np.abs(np.fft.fft2(b)) ** 2); n = F.shape[0]; c = n // 2; h = int(0.4 * n)
Fl = np.log10(F[c - h:c + h, c - h:c + h] + 1)
im = ax[1].imshow(Fl, cmap="magma", vmin=Fl.max() - 5, extent=[-0.4, 0.4, -0.4, 0.4], origin="lower")
fx, fy = lee.fc
ax[1].add_patch(Circle((-fx, -fy), lee.r_iris, fill=False, ec="cyan", lw=1))
for lab, (ux, uy) in (("0", (0, 0)), ("conj.", (fx, fy)), ("selected", (-fx, -fy))):
    ax[1].text(ux, uy + 0.035, lab, color="w", fontsize=6, ha="center")
ax[1].set_title("(b) Fourier plane of L1 and iris (log)"); ax[1].set_xlabel("spatial frequency (cycles/px)")
sandwich_schematic(ax[2], CFG); ax[2].set_title("(c) Sandwich model (z to scale)")
for t in ax[2].texts: t.set_fontsize(5.5)
fig.tight_layout(pad=0.3); fig.savefig("paperfig/fig1.png", dpi=300); plt.close(fig)

# ---------------- Fig 2: singular values + particle-plane images (true-scale markers)
d = np.load("results_v1/e1_images.npz"); Ir, If, ext = d["Ir"], d["If"], list(d["ext"]); A, B = d["posA"], d["posB"]
a_um = 0.25
fig = plt.figure(figsize=(W, 2.15))
a = fig.add_axes([0.065, 0.17, 0.27, 0.74])
sv0 = np.array(R["E0"]["sv_null"]); s5 = np.array(R["E1"]["S3"]["sv"]); s50 = np.array(R["E1b"]["S3"]["sv"])
s4 = np.array(R["E2"]["sv"])
for lab, sv, st in (("null (no actuation)", sv0, "k."), ("1 × 500 nm", s5, "o-"), ("4 × 500 nm", s4, "^-"),
                    ("1 × 50 nm", s50, "s-")):
    a.semilogy(np.arange(1, 21), (sv / np.median(sv))[:20], st, ms=2.5, lw=0.8, label=lab)
a.axhline(R["E0"]["mp_edge_over_median"], color="gray", ls=":", lw=0.8, label="noise edge (MP)")
a.set_xlabel("singular value index"); a.set_ylabel("σ / median(σ)"); a.legend(frameon=False)
a.set_title("(a) Singular values of ΔT (S3)"); a.set_xticks([1, 5, 10, 15, 20]); a.grid(alpha=0.3)
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
a.yaxis.set_major_locator(FixedLocator([1.1, 1.2, 1.3, 1.4, 1.5])); a.yaxis.set_minor_locator(NullLocator()); a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
vmax = If.max()
b1 = fig.add_axes([0.40, 0.17, 0.21, 0.74]); b2 = fig.add_axes([0.75, 0.17, 0.175, 0.74])
im1 = b1.imshow(Ir, extent=ext, origin="lower", cmap="inferno", interpolation="bicubic")
cb1 = fig.add_axes([0.615, 0.17, 0.010, 0.74]); fig.colorbar(im1, cax=cb1)
b1.plot(A[0], A[1], "+", color="cyan", ms=7, mew=0.9)
b1.set_title("(b) random pattern"); b1.set_xlabel("x (µm)"); b1.set_ylabel("y (µm)")
im2 = b2.imshow(If, extent=ext, origin="lower", cmap="inferno", vmax=vmax, interpolation="bicubic")
b2.add_patch(Circle((A[0], A[1]), a_um, fill=False, ec="cyan", lw=0.9))
b2.add_patch(Circle((B[0], B[1]), a_um, fill=False, ec="cyan", lw=0.9, ls="--"))
b2.text(A[0] - 0.5, A[1] + 0.55, "A", color="cyan", fontsize=6, ha="right")
b2.text(B[0] + 0.45, B[1] + 0.55, "B", color="cyan", fontsize=6)
b2.set_xlim(A[0] - 4, A[0] + 4); b2.set_ylim(A[1] - 4, A[1] + 4)
b2.set_title("(c) SVD focus (zoom)"); b2.set_xlabel("x (µm)"); b2.set_ylabel("y (µm)")
cb = fig.add_axes([0.93, 0.17, 0.010, 0.74]); fig.colorbar(im2, cax=cb).set_label("intensity (a.u.)", fontsize=6)
fig.savefig("paperfig/fig2.png", dpi=300); plt.close(fig)

# ---------------- Fig 3: multi-particle, actuation, viscosity
E2 = R["E2"]; en = np.array(E2["eta_now"]); eb = np.array(E2["eta_B"]); idl = np.array(E2["ideal"])
M = np.concatenate([en / idl, eb / idl], 1)
fig, ax = plt.subplots(1, 3, figsize=(W, 2.2), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
im = ax[0].imshow(M, cmap="viridis", vmin=0, vmax=0.6, aspect="auto")
K = en.shape[1]
ax[0].set_xticks(range(2 * K)); ax[0].set_xticklabels([f"P{k+1}" for k in range(K)] + [f"P{k+1}′" for k in range(K)])
ax[0].set_yticks(range(M.shape[0])); ax[0].set_yticklabels([f"v{i+1}" for i in range(M.shape[0])])
ax[0].axvline(K - 0.5, color="w", lw=1)
ax[0].set_title("(a) η/η_ideal: current (P) | TM_B (P′) positions")
plt.colorbar(im, ax=ax[0], fraction=0.05, pad=0.02)
mt = R["mechanics"]; w = np.array(mt["w"]) * 100
for name, st in (("500nm", "o-"), ("50nm", "s--")):
    ax[1].semilogy(w, mt[name]["t_move"], st, ms=2.5, lw=0.8, label=f"{name.replace('nm',' nm')}: time to move 2 µm (s)")
    ax[1].semilogy(w, mt[name]["brown_1s"], st, ms=2.5, lw=0.8, alpha=0.45, label=f"{name.replace('nm',' nm')}: Brownian rms in 1 s (µm)")
ax[1].set_xlabel("glycerol (wt%)"); ax[1].legend(frameon=False, fontsize=5.3); ax[1].grid(alpha=0.3)
ax[1].set_title("(b) Magnetic actuation vs Brownian motion")
E4 = R["E4"]
ax[2].plot(np.array(E4["w"]) * 100, E4["S3"], "^-", ms=3, lw=0.8, label="E4 (S3)")
ax[2].plot([70], [np.max(R["E1"]["S3"]["eta_now"]) / R["E1"]["ideal"]], "ko", ms=3, label="E1 (same conditions)")
ax[2].set_ylim(0, 0.8); ax[2].set_xlabel("glycerol (wt%)"); ax[2].set_ylabel("η / η_ideal"); ax[2].grid(alpha=0.3)
ax[2].legend(frameon=False); ax[2].set_title("(c) Focusing on 500 nm particle")
fig.tight_layout(pad=0.3); fig.savefig("paperfig/fig3.png", dpi=300); plt.close(fig)
print("ok")
