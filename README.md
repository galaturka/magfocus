# magfocus

Open simulation of selective laser focusing onto magnetically actuated nanoparticles inside a
scattering medium, using a digital micromirror device (DMD) and the singular value decomposition (SVD)
of a differential transmission matrix (TM).

Project page: https://galaturka.github.io/magfocus/

This code accompanies the short paper *Toward Laser Targeting in Scattering Tissue: Selective Light
Focusing onto Magnetically Actuated Nanoparticles via Differential Transmission Matrix*
(U. G. Kırabalı and H. Üvet, ICAME 2026), part of an M.Sc. thesis at Yildiz Technical University.

## What it models

The full light path, in order:

1. Vialux V-7001 DMD with an eight-level Lee hologram; an iris in the Fourier plane selects one order.
2. Relay and 40× condenser imaging the DMD onto three adhesive-tape layers (rough phase screens).
3. Coverslip and a 70 wt% glycerol–water chamber with micromod nanomag-D (500 nm) or synomag-D (50 nm)
   particles, scattering according to a separable scalar Mie kernel.
4. Second coverslip and three more tape layers, hiding the particles from the camera.
5. 40×/0.65 objective and a hardware-triggered camera with shot noise, read noise, 12-bit ADC and
   laser intensity noise.
6. NdFeB magnet actuation (datasheet magnetisation, Stokes drag with Faxén wall correction) and
   Brownian motion during acquisition.

The TM is measured with Hadamard patterns and four-step phase shifting, the particles are moved
A → B → A, and three processing strategies are compared (S1 simple difference, S2 A–B–A difference,
S3 A–B–A with global phase alignment).

## Run

    pip install -r requirements.txt
    python run_all.py --out results_quick --quick      # installation check only (16 modes; results not meaningful)
    python run_all.py --out results --seeds 5          # full run, about 1 h on one core

The first run of a configuration precomputes the medium responses and caches them in
`<out>/media_cache.pkl` (about 600 MB for the full configuration).

## Repository layout

| Path | Contents |
|---|---|
| `magfocus/` | the simulation package (`config.py` holds every parameter) |
| `run_all.py` | runs all experiments (E0–E4) with optional repeated realisations |
| `paper_v1/` | the exact scripts that produced the ICAME 2026 short paper (run from the repository root) |
| `results_v1/` | their outputs: `results.json`, particle-plane images and the paper figures |
| `docs/` | the GitHub Pages project site |

`run_all.py` draws random numbers in a different order from `paper_v1/`, so its single-realisation
numbers differ from the paper while their statistics agree.

## Assumptions and limitations

- Scalar, forward-only propagation: no polarisation, no reflections between layers.
- Particles are homogeneous spheres with no particle–particle or particle–wall interaction.
- Tape roughness, magnetite optical constants and the iron content of the 500 nm particles are literature
  values; they are marked `VERIFY` in `magfocus/config.py` and should be calibrated.
- Drift is a mixture of two independent medium realisations (valid for small decorrelation).
- `results_v1/` comes from single realisations (spread of about ±0.1 in normalised enhancement).

## Citation

See `CITATION.cff`, or use:

    @inproceedings{kirabali2026magfocus,
      author    = {K{\i}rabal{\i}, Ufuk G{\"o}rkem and {\"U}vet, H{\"u}seyin},
      title     = {Toward Laser Targeting in Scattering Tissue: Selective Light Focusing onto
                   Magnetically Actuated Nanoparticles via Differential Transmission Matrix},
      booktitle = {International Conference on Advances in Mechanical Engineering (ICAME 2026)},
      address   = {Istanbul, T{\"u}rkiye},
      year      = {2026}
    }

## License

MIT, see `LICENSE`.
