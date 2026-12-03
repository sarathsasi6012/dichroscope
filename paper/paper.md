---
title: 'dichroscope: reproducible reduction of soft X-ray absorption, magnetic circular and linear dichroism data'
tags:
  - Python
  - X-ray absorption spectroscopy
  - XMCD
  - XMLD
  - sum rules
  - synchrotron
authors:
  - name: Sarath Sasi
    affiliation: 1
affiliations:
  - name: (affiliation)
    index: 1
date: (date)
bibliography: paper.bib
---

<!-- DRAFT OUTLINE for the Journal of Open Source Software (JOSS); about 750-1750 words in the final version -->

# Summary
X-ray magnetic circular dichroism (XMCD) and X-ray magnetic linear dichroism (XMLD) at the transition-metal L₂,₃ edges give element-specific spin and orbital moments and magnetic anisotropy [@Thole1992; @Carra1993; @Chen1995; @vanderLaan2014].

Dichroscope converts raw beamline files into normalised spectra, dichroism, sum-rule moments with error bars, and element-specific hysteresis loops. It also exports fit targets for multiplet calculations [@Haverkort2016].

Every result comes from one function, `pipeline.run_dataset`. The batch command line, the step-by-step Jupyter notebooks and a PyQt6 desktop application all call it. The numbers are therefore identical whichever interface is used.

# Statement of need
<!-- Points to develop:
- Data reduction is usually done with ad hoc scripts.
- Choices that change the moments are rarely documented:
  - helicity-dependent normalisation;
  - the edge-step model;
  - XMCD baseline;
  - outlier scans.
- Existing tools and their scope (cite them):
  - beamline-specific GUIs;
  - Larch [@Newville2013], for hard-X-ray XAFS.
- Gap: open, tested, beamline-independent processing for soft-X-ray dichroism. It should include:
  - error propagation;
  - systematic checks (pre- vs affine matching);
  - hysteresis-loop QC by time reversal;
  - explicit conventions for multiplet fitting.
-->

# Methods and design
<!--
- Data model: a scan dictionary, a reader registry, and beamline TOML files. Included:
  - Diamond I10 NeXus (two end stations; three detectors);
  - generic text.
- Normalisation: one background and edge-jump fit on the polarisation-averaged reference, applied to all scans (equations in docs/methods.md).
- Sum rules with a systematic error from the scan-matching choice.
- Hysteresis: asymmetry, symmetrisation, the even-part artefact metric.
- Projects: datasets.csv as the single source of truth for scan selection and exclusions.
- Testing:
  - closed-form sum-rule tests;
  - synthetic I10 NeXus generator;
  - continuous integration.
-->

# Example
<!-- Figure: the demo project (synthetic Ni L2,3 spectra) -> step figures and the sum-rule figure. Optionally a published dataset once it is public. -->

# Acknowledgements
<!-- Beamtimes and staff at Diamond I10; funding. -->

# References
