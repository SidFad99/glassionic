# Data resources

| File | Description |
|------|-------------|
| `sciglass_LiNa_curated.csv` | Curated dataset used to train the models. One row per (glass, temperature). Columns: `glasno`, `ion`, `T_K`, `logSigma_Scm` (= log10 of conductivity in S/cm), and the atomic-% of each element. **10,128 glasses / 20,305 measurements.** |
| `compound_library.json` | The 94 glass components available in the app (formula, atomic composition, chemistry class, and number of glasses containing it). Extracted from SciGlass `MolPc`/composition tables. |
| `model_features.json` | The 41 model features, element property table (radius, charge, electronegativity, role), and element list. |
| `model_metrics.json` | Cross-validated performance per ion. |

## Provenance & curation
Source: open-source release of the **SciGlass** database (ODbL). Composition is
element-level (from the `AtMol` table); conductivity is derived from tabulated
log-resistivity at 20/100/150/300 °C as `log10(sigma) = -log10(rho)`.

Curation steps: keep Li- or Na-bearing glasses with electrical data; remove
electronic/polaronic conductors (>2% of V/Cr/Mn/Fe/Co/Ni/Cu/Mo); restrict to a
physically admissible band; average replicate measurements of identical
composition to suppress inter-laboratory scatter.

## Anion coverage
Oxide, fluoride, chloride, bromide, iodide, sulfide, selenide and nitride
chemistries are all represented (1,711 halide- and 1,112 sulfide-bearing glasses).

## Model
Separate LightGBM gradient-boosted models per ion. Honest, leakage-free
**group-wise** cross-validation: Na+ R2 = 0.863, Li+ R2 = 0.842 (RMSE ~1.1 decades).
The full model is serialised in `../src/engine.json` and runs in the browser and
in `../python/predict.py`.
