# TopoChip species selectivity

Gap geometry and scale-dependent species selectivity in microtopographic antifouling design

Version 1.0.0. This directory contains the Python scripts for the independent experimental-data reanalysis. The complete versioned release asset, `TopoChip_selectivity_v1.0.0.zip`, contains the scripts, derived design-level data, regression estimates, matching assignments, predictive evaluations and final figures. The original snake-scale model remains in its existing directories.

## Source data

Romero M, Luckett J, Dubern JF et al (2025) Combinatorial discovery of microtopographical landscapes that resist biofilm formation through quorum sensing mediated autolubrication. Nature Communications 16:5295. https://doi.org/10.1038/s41467-025-60567-x

Obtain the Source Data workbook `41467_2025_60567_MOESM8_ESM.xlsx` from the cited article. Its SHA-256 is `0832221ab4a1f2c74d611d4f7421392031cdcc493442a5ee9b497b9f9ed56af7`. The original workbook is not redistributed. Two records with inconsistent geometric descriptors are excluded from the primary analysis.

## Reproduction

From this subdirectory, create a Python environment, install the requirements, and run:

```
python -m pip install -r analysis/requirements.txt
python analysis/extract_fit.py /path/to/41467_2025_60567_MOESM8_ESM.xlsx
python analysis/finish_analysis.py
python analysis/robustness.py
python analysis/make_manuscript_outputs.py
python analysis/design_application.py
python analysis/publication_figures.py
```

The scripts write tables into `analysis/results/`, LaTeX macros into the root and figures into `figures/`. The final two scripts produce single-feature, matched-balance and joint-attachment analyses and publication-sized figures. Cite the experimental source separately.

The release asset contains the complete output set with checksums. The GitHub-generated source archive alone does not include those derived outputs.
