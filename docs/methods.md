# Methods, equations and conventions

## 1 Signal and I₀
For every energy point, μ(E) = S(E)/I₀(E). Here S is the detector signal:
- TEY: sample drain current;
- TFY: front photodiode;
- TFY2: side photodiode.

I₀ is the mirror drain current. Points are dropped when I₀ ≤ 2 % of the scan median (beam loss or top-up gaps) or when a value is not finite. Energies are sorted.

## 2 Averaging and normalisation (`process.py`, `normalise.py`)
1. **Common grid.** All scans are interpolated onto the overlap of their energy ranges, with the median step.
2. **Scan matching.**
   - Default for XMCD ("pre"): μ_i → μ_i/α_i. The gain α_i is set so that the pre-edge level of each scan equals that of the reference.
   - Default for XMLD, and a systematic check for XMCD ("affine"): μ_i ≈ α_i ref + β_i, fitted on the pre- and post-edge windows together.
   - The reference is iterated twice.
3. **Background and edge jump.** These are fitted once, on the polarisation-averaged reference:

   ref(E) ≈ a + b(E − E₀) + J·[⅔ s(E − E_L3) + ⅓ s(E − E_L2)],  with s(x) = ½ + arctan(x/w)/π and w = 0.5 eV.

   The fit is linear least squares over the pre- and post-edge windows together. The long lever arm fixes the slope. The same transform μ_norm = (μ − a − b(E − E₀))/J is then applied to every scan.

   Normalising each polarisation separately would leak (scale error) × XAS into the dichroism (Stöhr & Siegmann 2006, ch. 10).
4. **Plausibility check.** The ratio (white-line maximum)/J must lie in [2, 60]. If it does not, the spectra are normalised to the signed L₃ extremum. This also turns an inverse-yield dip into a peak. In that case only the ratio m_orb/m_spin,eff is reported.
5. **Errors.** The error is the scan-to-scan standard error of the mean. A scan is flagged as an outlier when its rms deviation from the group median is more than 3 × the median rms.

## 3 Dichroism
- **XMCD.** Δμ = μ⁺ − μ⁻ = −sign(B)(μ_PC − μ_NC).
  - At I10, PC is the photon spin along the beam.
  - μ⁺ (μ⁻) is the absorption with photon spin parallel (antiparallel) to the majority-spin moment (Chen et al. 1995).
  - For a 3d moment along B, Δμ(L₃) < 0.
  - A straight line through the pre- and post-edge windows is subtracted. This removes PC/NC drift that is linear in time.
- **XMLD.** LV − LH. For a rotation about the vertical axis by an angle a from normal incidence:
  - I(LV) = μ_ab;
  - I(LH) = cos²a μ_ab + sin²a μ_c;
  - so LV − LH = sin²a (μ_ab − μ_c).

## 4 Sum rules (`sumrules.py`)
With the integrals
- p = ∫_{L₃} Δμ dE,
- q = ∫_{L₃+L₂} Δμ dE,
- r = ∫_{L₃+L₂} (μ⁺ + μ⁻ − step) dE, with a step of height 2 (= 2 × edge jump),

the moments are

m_orb = −4q n_h / (3r P_circ),   m_spin,eff = −(6p − 4q) n_h / (r P_circ),   m_orb/m_spin,eff = 2q/(9p − 6q).

The references are Thole et al., PRL 68, 1943 (1992); Carra et al., PRL 70, 694 (1993); and Chen et al., PRL 75, 152 (1995).

Notes on the inputs and errors:
- **Hole number.** n_h is a nominal value (`edges.py`). It can be overridden per project, for example with a value from DFT or multiplet calculations.
- **jj mixing.** The spin sum rule needs a jj-mixing correction for the early 3d metals: Cr, Mn and Fe (Teramura et al., JPSJ 65, 1053 (1996); Piamonteze et al., PRB 80, 184410 (2009)).
- **Errors.** The statistical error comes from the scan-to-scan errors. It is combined in quadrature with |pre − affine|.
- **Detector.** Sum rules are evaluated only for electron yield. Fluorescence yield is not proportional to absorption at the 3d L edges, because the fluorescence yield depends on the final state (de Groot et al., Solid State Commun. 92, 991 (1994)), and the signal can saturate.

## 5 Field sweeps (`hysteresis.py`)
At each field B and polarisation p:
- X_p(B) = I(E_L3)/I₀ − I(E_pre)/I₀;
- A(B) = (X_a − X_b)/(X_a + X_b), with (a, b) = (pc, nc) or (lh, lv).

Time reversal requires A_down(B) = −A_up(−B). From this:
- the even part [A_down(B) + A_up(−B)]/2 is reported as an artefact or an exchange-bias measure;
- the loop used for the numbers is the symmetrised one, [A_down(B) − A_up(−B)]/2.

## 6 Sample temperature
The two I10 end stations report temperature differently:
- **Electromagnet end station.** The Lakeshore "cryostat" channel is the cold head. A reading ≤ 15 K means base temperature; the sample is then at 20 K.
- **High-field magnet.** The `itc3` sensor is the sample temperature.

Both rules are in `configs/i10.toml`, section `[temperature]`.

## References
- J. Stöhr, H. C. Siegmann, *Magnetism: From Fundamentals to Nanoscale Dynamics*, Springer (2006).
- G. van der Laan, A. I. Figueroa, Coord. Chem. Rev. 277–278, 95 (2014).
- F. M. F. de Groot, *Multiplet effects in X-ray spectroscopy*, Coord. Chem. Rev. 249, 31 (2005).
