"""Figures for the v1 report."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 150})


def _img(ax, I, extent, title, cmap="inferno", vmax=None, marks=None, mcol="cyan", mrad=0.25):
    im = ax.imshow(I, extent=extent, origin="lower", cmap=cmap, vmax=vmax, interpolation="bicubic")
    ax.set_title(title); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    if marks is not None:
        for (x, y) in marks:
            ax.add_patch(Circle((x, y), mrad, fill=False, ec=mcol, lw=1.0))   # true particle radius
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    return im


def fig_setup(lee, g, levels_focus, cfg, path):
    fig = plt.figure(figsize=(11, 3.2))
    ax1 = fig.add_subplot(1, 4, 1)
    b, (x0, tot) = lee.dmd_image(levels_focus)
    sub = b[x0 + tot // 2 - 48:x0 + tot // 2 + 48, x0 + tot // 2 - 48:x0 + tot // 2 + 48]
    ax1.imshow(sub, cmap="gray", interpolation="nearest")
    ax1.set_title("DMD Lee pattern (96×96 px zoom)"); ax1.set_xticks([]); ax1.set_yticks([])
    ax2 = fig.add_subplot(1, 4, 2)
    F = np.fft.fftshift(np.abs(np.fft.fft2(b)) ** 2)
    n = F.shape[0]; c = n // 2; h = int(0.40 * n)
    Fl = np.log10(F[c - h:c + h, c - h:c + h] + 1)
    ax2.imshow(Fl, cmap="magma", vmin=Fl.max() - 5, extent=[-h / n, h / n, -h / n, h / n], origin="lower")
    fx, fy = lee.fc
    ax2.add_patch(Circle((-fx, -fy), lee.r_iris, fill=False, ec="cyan", lw=1.2))
    for lab, (ux, uy) in (("0", (0, 0)), ("+1", (fx, fy)), ("selected order", (-fx, -fy))):
        ax2.text(ux, uy + 0.03, lab, color="w", fontsize=7, ha="center")
    ax2.set_title("Fourier plane of L1 (log) + iris"); ax2.set_xlabel("cycles / DMD px")
    ax3 = fig.add_subplot(1, 4, 3)
    _, u = lee_full(lee, levels_focus)
    ext = [g.x[0], g.x[-1], g.x[0], g.x[-1]]
    ax3.imshow(np.abs(u), extent=ext, origin="lower", cmap="gray")
    ax3.set_xlim(-100, 100); ax3.set_ylim(-100, 100)
    ax3.set_title("|field| on input tape surface"); ax3.set_xlabel("x (µm)")
    ax4 = fig.add_subplot(1, 4, 4)
    sandwich_schematic(ax4, cfg)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def lee_full(lee, levels):
    pm = np.full((lee.nF, lee.nF), np.nan, np.float32)
    for q, y, x in zip(levels, lee.mp_y, lee.mp_x):
        pm[y:y + lee.mp, x:x + lee.mp] = lee.level_phase(q)
    return pm, lee.to_sample(lee.binary(pm))


def sandwich_schematic(ax, cfg):
    layers = []
    for i in range(cfg["n_tapes_in"]):
        layers += [("tape (backing+adhesive)", cfg["t_backing_um"] + cfg["t_adhesive_um"], "#d9c38a")]
    layers += [("coverslip", cfg["t_coverslip_um"], "#cfe8f3"),
               (f"glycerol {int(cfg['glycerol_w']*100)}% + particles", cfg["t_chamber_um"], "#f3e3cf"),
               ("coverslip", cfg["t_coverslip_um"], "#cfe8f3")]
    for i in range(cfg["n_tapes_out"]):
        layers += [("tape", cfg["t_backing_um"] + cfg["t_adhesive_um"], "#d9c38a")]
    z = 0
    for name, t, col in layers:
        ax.add_patch(Rectangle((0, -z - t), 1, t, fc=col, ec="k", lw=0.5))
        if t > 50:
            ax.text(0.5, -z - t / 2, name, ha="center", va="center", fontsize=6)
        z += t
    zp = cfg["n_tapes_in"] * (cfg["t_backing_um"] + cfg["t_adhesive_um"]) + cfg["t_coverslip_um"] + cfg["t_chamber_um"]
    for xx in (0.3, 0.55, 0.75):
        ax.add_patch(Circle((xx, -zp + 6), 3.5, color="k"))
    ax.annotate("DMD image (Lee, +1 order)", (0.5, 0), (0.5, 60), ha="center", fontsize=6,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("to 40×/0.65 objective + camera", (0.5, -z), (0.5, -z - 60), ha="center", fontsize=6,
                arrowprops=dict(arrowstyle="<-"))
    ax.set_xlim(0, 1); ax.set_ylim(-z - 90, 90); ax.set_xticks([])
    ax.set_ylabel("z (µm)"); ax.set_title("Sandwich model (to scale in z)")


def fig_focus(panels, path, suptitle):
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 3.0))
    for ax, p in zip(np.atleast_1d(axs), panels):
        _img(ax, p["I"], p["extent"], p["title"], vmax=p.get("vmax"), marks=p.get("marks"),
             cmap=p.get("cmap", "inferno"), mrad=p.get("mrad", 0.25))
        if "lim" in p:
            ax.set_xlim(*p["lim"]); ax.set_ylim(*p["lim"])
    fig.suptitle(suptitle); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_sv(curves, path, mp=None):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for lab, sv, style in curves:
        ax.semilogy(np.arange(1, len(sv) + 1), sv / np.median(sv), style, label=lab, ms=3)
    ax.set_xlim(0.5, 30.5); ax.set_xlabel("singular value index"); ax.set_ylabel("σ / median(σ)")
    if mp is not None:
        ax.axhline(mp, color="gray", ls=":", lw=1, label="Marchenko–Pastur edge (noise)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_selectivity(eta_now, eta_B, ideal, imgs, extent, marks, path):
    K = eta_now.shape[1]
    nv = eta_now.shape[0]
    fig = plt.figure(figsize=(12, 6.2))
    ax = fig.add_axes([0.05, 0.56, 0.28, 0.38])
    M = np.concatenate([eta_now / ideal[None], eta_B / ideal[None]], 1)
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(2 * K)); ax.set_xticklabels([f"P{k+1}" for k in range(K)] + [f"P{k+1}'(B)" for k in range(K)], fontsize=7)
    ax.set_yticks(range(nv)); ax.set_yticklabels([f"v{i+1}" for i in range(nv)])
    ax.set_title("η / η_ideal  (current positions | positions during TM_B)")
    plt.colorbar(im, ax=ax, fraction=0.05)
    for i, I in enumerate(imgs[:8]):
        a = fig.add_axes([0.38 + (i % 4) * 0.155, 0.56 - (i // 4) * 0.48, 0.14, 0.36])
        a.imshow(I, extent=extent, origin="lower", cmap="inferno", interpolation="bicubic")
        for k, (x, y) in enumerate(marks):
            a.add_patch(Circle((x, y), 0.25, fill=False, ec="cyan", lw=0.8))   # true particle radius
            a.text(x + 1.5, y + 1.5, f"P{k+1}", color="cyan", fontsize=6)
        a.set_title(f"focus with v{i+1}", fontsize=8); a.set_xticks([]); a.set_yticks([])
    ax2 = fig.add_axes([0.05, 0.08, 0.28, 0.36])
    best = M[:, :K].max(0)
    ax2.bar(np.arange(K), best, color="tab:blue")
    ax2.set_xticks(range(K)); ax2.set_xticklabels([f"P{k+1}" for k in range(K)])
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("best η/η_ideal over v1..v8")
    ax2.set_title("Addressability of each particle")
    fig.savefig(path); plt.close(fig)


def fig_drift(x, curves, path, xlabel):
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for lab, y, st in curves:
        ax.semilogx(x, y, st, label=lab)
    ax.set_xlabel(xlabel); ax.set_ylabel("η / η_ideal"); ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_mechanics(mech_tab, eta_visc, path):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    w = mech_tab["w"]
    for name, st in (("500nm", "o-"), ("50nm", "s--")):
        d = mech_tab[name]
        axs[0].semilogy(w * 100, d["t_move"], st, label=f"{name}: time to move 2 µm")
        axs[0].semilogy(w * 100, d["brown_1s"], st, alpha=0.5, label=f"{name}: Brownian rms in 1 s (µm)")
        axs[1].semilogy(w * 100, d["control"], st, label=name)
    axs[0].set_xlabel("glycerol (wt %)"); axs[0].legend(fontsize=6); axs[0].grid(alpha=0.3)
    axs[0].set_title("Magnetic actuation vs Brownian motion")
    axs[1].axhline(1, color="k", lw=0.8)
    axs[1].set_xlabel("glycerol (wt %)"); axs[1].set_ylabel("Δx / Brownian rms during move")
    axs[1].set_title("Controllability (>1: deterministic)"); axs[1].legend(fontsize=7); axs[1].grid(alpha=0.3)
    if eta_visc is not None:
        for lab, y, st in eta_visc["curves"]:
            axs[2].plot(eta_visc["w"] * 100, y, st, label=lab)
        axs[2].set_ylim(0, 1.05); axs[2].set_xlabel("glycerol (wt %)"); axs[2].set_ylabel("η / η_ideal")
        axs[2].set_title("Focusing on 500 nm particle vs viscosity"); axs[2].legend(fontsize=7); axs[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
