"""All model parameters in one place.
Values marked VERIFY are assumptions that should be checked against
datasheets or calibration measurements before the results are used
quantitatively."""
import numpy as np

CFG = dict(
    # ---------------- light source ----------------
    wavelength_um=0.671,          # CNI SLM laser, 671 nm (single longitudinal mode)
    laser_power_mW=200.0,
    laser_rin=0.005,              # relative intensity noise per frame (rms) VERIFY

    # ---------------- DMD + Lee hologram ----------------
    dmd_pitch_um=13.68,           # Vialux V-7001 (DLP7000)
    f1_mm=200.0, f2_mm=150.0, f3_mm=200.0,
    f_condenser_mm=5.0,           # 40x air condenser with 200 mm tube lens VERIFY
    macropixel_px=32,             # DMD pixels per macropixel side (8.2 um at sample)
    n_signal=16,                  # signal macropixels per side -> N = 256 modes
    ref_frame=2,                  # reference frame width (macropixels)
    lee_carrier=(1/4, 1/8),       # carrier (cycles/px) -> 8 phase levels
    iris_rel_radius=0.45,         # iris radius / carrier spacing

    # ---------------- simulation grid ----------------
    grid_n=640,                   # BPM grid points per side
    decim=2,                      # DMD pixels per grid pixel (Lee pattern is computed on
                                  # the full DMD grid and band-limited exactly by the iris)
    absorber_frac=0.10,           # absorbing boundary width (fraction of side)

    # ---------------- sandwich sample (z downward) ----------------
    n_backing=1.48, t_backing_um=38.0,   # tape backing (cellulose acetate) VERIFY
    n_adhesive=1.47, t_adhesive_um=20.0, # acrylic adhesive VERIFY
    n_tapes_in=3, n_tapes_out=3,
    rough_sigma_um=0.8,           # rms height of matte tape surface VERIFY (calibrate)
    rough_corr_um=2.5,            # correlation length of matte surface VERIFY
    dn_inner=0.03,                # effective index step at tape-on-tape interfaces
                                  # (adhesive partially index-matches matte surface) VERIFY
    n_glass=1.523, t_coverslip_um=170.0,
    t_chamber_um=100.0,           # double-sided tape spacer VERIFY
    glycerol_w=0.70,              # glycerol mass fraction in chamber
    temperature_C=22.0,

    # ---------------- imaging ----------------
    na_obj=0.65,                  # 40x/0.65 air objective on output tape VERIFY
    cam_roi=128,                  # camera ROI (grid px; object-side pixel = dx)
    full_well_e=10000.0,          # VERIFY (camera datasheet)
    read_noise_e=3.0,             # VERIFY
    adc_bits=12,
    mean_fill=0.15,               # mean signal / full well (exposure setting)
    frame_norm=True,              # normalise each frame by its mean (removes laser RIN)
    fps=1000.0,                   # frame rate during TM acquisition (ROI) VERIFY

    # ---------------- particles ----------------
    particle="500nm",
    roi_part=160,                 # particle-plane overview ROI (grid px)
    win_part=64,                  # analysis window around each particle (grid px)
    mie_lmax=8,                   # max Legendre order of scalar Mie kernel

    # ---------------- magnet ----------------
    magnet_R_mm=5.0, magnet_L_mm=10.0, magnet_Br_T=1.3,   # NdFeB cylinder VERIFY
    magnet_dist_mm=5.0,           # magnet face to particle distance VERIFY
    target_disp_um=2.0,           # commanded displacement A -> B

    # ---------------- drift ----------------
    tau_c_s=1e9,                  # medium decorrelation time (inf = static)
    global_phase_rms=0.0,         # rad, random-walk step per TM
    n_brown_blocks=4,             # Brownian position updates per TM acquisition
    brownian=True,

    seed=1,
)

PARTICLES = {
    # micromod nanomag-D 09-00-502 (datasheet rev. 09.02.2024)
    "500nm": dict(d_nm=500.0, density=3000.0, solid_mg_ml=10.0, per_ml=5.1e10,
                  iron_frac=0.50,          # NOT in datasheet: assumed from synomag-D ratio VERIFY
                  M80=51.0, Ms=73.0,       # Am^2/kg iron at 80 kA/m and >800 kA/m
                  mag_volfrac=None),
    # micromod synomag-D 104-00-501
    "50nm": dict(d_nm=50.0, density=2500.0, solid_mg_ml=20.0, per_ml=1.2e14,
                 iron_mg_ml=10.0, M80=100.0, Ms=110.0, mag_volfrac=None),
}

OPTICAL = dict(
    n_magnetite=2.42 + 0.58j,     # at ~671 nm, literature range VERIFY
    rho_magnetite=5170.0,
    n_dextran=1.50,               # hydrated dextran matrix VERIFY
    rho_dextran=1600.0,
)


def derived(cfg):
    d = {}
    lam = cfg["wavelength_um"]
    m = (cfg["f2_mm"] / cfg["f1_mm"]) * (cfg["f_condenser_mm"] / cfg["f3_mm"])
    d["mag_dmd_to_sample"] = m
    d["dx_dmd"] = cfg["dmd_pitch_um"] * m             # one DMD pixel at the sample
    d["dx"] = d["dx_dmd"] * cfg["decim"]              # simulation grid step
    d["L"] = d["dx"] * cfg["grid_n"]
    d["k0"] = 2 * np.pi / lam
    w = cfg["glycerol_w"]
    d["n_liquid"] = 1.3330 + 0.1399 * w               # linear in mass fraction
    d["N_modes"] = cfg["n_signal"] ** 2
    return d
