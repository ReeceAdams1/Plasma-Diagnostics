# Plasma Imaging Portfolio (Interferometry, TIE, PRAD)

This folder contains three small, interview-ready demos:

1. **Interferometry (FFT demodulation)** — `interferometry_pipeline.py`
   - Generates a synthetic interferogram with carrier fringes.
   - Recovers wrapped phase via Takeda-style FFT bandpass, unwraps, removes carrier plane.
   - Converts phase → line-integrated electron density using λ = 532 nm and the critical density relation.
   - Figure: `interferometry_pipeline_demo.png`.

2. **Shadowgraphy / TIE phase retrieval** — `tie_shadowgraphy_demo.py`
   - Synthesizes a defocus pair (I(z±Δz)) from a known phase.
   - Inverts the Transport-of-Intensity Equation using FFT Poisson solver to recover phase.
   - Figure: `shadowgraphy_TIE_demo.png`.

3. **Proton radiography deflection calculator** — `prad_deflection_calculator.py`
   - Computes magnetic deflection angle and detector shift vs energy.
   - Plot: `prad_deflection_vs_energy.png`.

## How to run
```bash
python interferometry_pipeline.py
python tie_shadowgraphy_demo.py
python prad_deflection_calculator.py
```

## Talking points
- Interferometry: FFT demod → unwrap → density; calibration via λ and N_c; Abel inversion if axisymmetric.
- TIE: ∂I/∂z measurement → Poisson inversion; assumptions and boundary handling.
- PRAD: geometry, linear vs caustic, energy scaling.
