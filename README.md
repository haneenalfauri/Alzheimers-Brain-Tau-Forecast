# Alzheimers-Brain-Tau-Forecast

**Predicting regional tau-PET accumulation in Alzheimer's disease from longitudinal ADNI imaging.**

Given a subject's current tau-PET scan, the matching amyloid-PET scan and basic clinical information, machine learning models predict tau SUVR at the next visit in 80 brain regions. A neural network (MLP), ridge regression and a random forest are compared under the same subject-level nested cross-validation, against a no-change baseline, and an ablation study measures what each group of inputs contributes.

## In plain words

In Alzheimer's disease, a protein called **tau** slowly builds up in the brain, starting near the memory centres and spreading outward over years. More tau means more damage and more memory loss.

If we could predict **where and how fast tau will grow in a particular person**, it would help choose the right patients for drug trials, check whether a treatment is slowing the disease, and plan care earlier. Tau scans are expensive, so they can't simply be repeated every few months.

This project trains machine learning models to look at a person's brain scan today and **predict their next scan**, region by region. Tau changes slowly, so "nothing will change" is already a decent guess. The model is only useful if it beats that guess, so every result is compared against it.

**Result:** the best model, a random forest, cuts prediction error by 5.6% compared with "no change", with the biggest gains (10–14%) in temporal and parietal regions where Alzheimer's tau spreads early. Simpler models beat the neural network. Over 1–2 years, tau changes about as much as the measurement noise in the scans, so better forecasts will need longer follow-up or cleaner measurements, not just bigger models.

## Contents

- [In plain words](#in-plain-words)
- [Background](#background)
- [Data](#data)
- [Method](#method)
- [Findings](#findings)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Limitations and next steps](#limitations-and-next-steps)

## Background

Neurofibrillary tau tangles spread through the brain in a fairly stereotyped order, starting in the medial temporal lobe (entorhinal cortex, hippocampus) and moving into the neocortex. Regional tau burden tracks cognitive decline more closely than amyloid does. Forecasting where and how fast tau will accumulate in an individual could help pick participants and endpoints for clinical trials.

This project asks:

1. Can an MLP forecast next-visit regional tau better than assuming no change?
2. How much do amyloid and demographic and genetic information (age, sex, APOE4, diagnosis) add on top of the current tau scan?
3. For which groups of patients are forecasts least reliable?

## Data

All data come from the [Alzheimer's Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu). Access requires an approved application, and the data cannot be redistributed, so **no ADNI data are included in this repository**.

| Table | Used for |
|---|---|
| `UCBERKELEY_TAUPVC_6MM` | Regional tau-PET SUVR (partial-volume corrected) |
| `UCBERKELEY_AMY_6MM` | Regional amyloid-PET SUVR |
| `ADNIMERGE` | Age, sex, APOE4 copies, baseline diagnosis |

**Regions:** 34 Desikan-Killiany cortical regions and 6 subcortical structures (amygdala, caudate, hippocampus, pallidum, putamen, thalamus) per hemisphere, giving 80 regions.

**Cohort construction**

1. Keep tau scans with complete regional SUVRs.
2. Pair each tau scan with the nearest amyloid scan within ±365 days.
3. Add covariates from ADNIMERGE. Age at scan is baseline age plus time since the baseline visit.
4. Keep subjects with at least two usable tau scans.

With the February 2024 ADNI tables this gives **781 tau scans from 311 subjects** (470 consecutive-scan pairs):

| Baseline diagnosis | Subjects | Scans | Age, mean ± SD | Male | APOE4 carriers |
|---|---|---|---|---|---|
| Cognitively normal (CN) | 81 | 207 | 75.1 ± 7.5 | 48% | 30% |
| Subjective memory complaints (SMC) | 109 | 265 | 71.4 ± 5.7 | 32% | 45% |
| Early MCI | 51 | 133 | 71.6 ± 7.0 | 61% | 45% |
| Late MCI | 48 | 121 | 73.4 ± 8.1 | 58% | 50% |
| Alzheimer's disease (AD) | 22 | 55 | 73.3 ± 9.8 | 73% | 64% |

Age, sex and APOE4 status all differ across diagnostic groups (ANOVA / χ², p < 0.01).

![Age at first tau scan by diagnosis and sex](docs/figures/cohort_age.png)

## Method

```
scan i ──► [Δt, tau_i (80), amyloid_i (80), age, sex, APOE4, diagnosis] ──► MLP ──► Δtau (80) ──► tau_{i+1} = tau_i + Δtau
```

- **Samples:** every pair of consecutive scans from the same subject. Each pair is weighted by `1 / pairs per subject`, so every subject contributes equally.
- **Target:** the network predicts the change in regional SUVR. The change is added back to the current scan for evaluation.
- **Model:** fully connected network with a linear 80-unit output layer, trained with MAE loss (Keras). The hyperparameter search covers activation (ReLU, ELU, leaky ReLU, swish), learning rate, depth (2–4 layers) and width (16–128 units).
- **Validation:** 5 × 5 nested cross-validation.
  - Folds are split **by subject**, so no person appears in both training and test data.
  - Folds are stratified by baseline diagnosis.
  - Inputs and targets are standardised using training-fold statistics only.
  - The inner loop selects hyperparameters, and the outer loop gives the performance estimate.
- **Baseline:** "no change" (tau at the next visit equals tau now). Given how slowly tau accumulates, any useful model has to beat it.
- **Statistics:** MAE per region and per subject. A paired Wilcoxon signed-rank test compares per-subject errors of the model and the baseline.
- **Ablation:** `tau`, `tau + amyloid`, `tau + amyloid + demographics`. The interval between scans is an input in every set.

## Findings

### Model comparison

All models use the same inputs (current tau + time to next scan), the same folds and the same patients. MAE is in SUVR units, averaged per subject; p-values are paired Wilcoxon tests of per-subject errors against the no-change baseline.

| Model | MAE | vs. no change | p |
|---|---|---|---|
| **Random forest** | **0.0899** | **−5.6%** | **3 × 10⁻⁶** |
| Ridge regression | 0.0918 | −3.5% | 0.004 |
| MLP (Keras) | 0.0927 | −2.7% | 0.024 |
| Mean change | 0.0944 | −0.8% | 0.57 |
| No change | 0.0952 | – | – |

The random forest is also significantly better than ridge regression, the runner-up (paired Wilcoxon p = 3 × 10⁻⁵).

<p align="center">
  <img src="docs/figures/model_comparison.png" alt="Model comparison" width="460">
</p>

Where the random forest improves on the no-change baseline (red = lower error). It improves in almost every region, most strongly in inferior and middle temporal, fusiform, inferior parietal and precuneus cortex (10–14%):

<p align="center">
  <img src="docs/figures/brain_rf_improvement_cortical.png" alt="Random forest improvement over baseline, cortical" width="480">
  <img src="docs/figures/brain_rf_improvement_subcortical.png" alt="Random forest improvement over baseline, subcortical" width="420">
</p>

**Random forest vs. MLP, region by region** (red = better than no change, blue = worse). The random forest improves almost every region; the MLP helps in temporal and parietal regions but is slightly worse than the baseline in many frontal and medial ones. Note the different colour scales (±10% vs. ±7%).

<table>
<tr>
<th>Random forest</th>
<th>MLP</th>
</tr>
<tr>
<td><img src="docs/figures/brain_rf_improvement_cortical.png" alt="Random forest improvement over baseline" width="400"></td>
<td><img src="docs/figures/brain_mlp_improvement_cortical.png" alt="MLP improvement over baseline" width="400"></td>
</tr>
</table>

### Inputs (ablation)

Each model was rerun with three input sets, with the same nested cross-validation. Values are MAE (SUVR) and % change vs. the no-change baseline (0.0952).

| Inputs | Random forest | MLP |
|---|---|---|
| tau + Δt | 0.0899 (−5.6%) | **0.0927 (−2.7%)** |
| tau + amyloid + Δt | 0.0899 (−5.6%) | 0.0935 (−1.8%) |
| tau + amyloid + demographics + Δt | 0.0899 (−5.6%) | 0.0940 (−1.3%) |

All random forest results are significant (p ≤ 2 × 10⁻⁵). For the MLP, only the tau-only model is (p = 0.024).

**What this shows**

- **"No change" is a strong baseline.** Over a typical 1–2 year interval, the error from assuming tau stays the same (≈ 0.095 SUVR) is about as large as the change itself. Regional tau-PET change at this time scale is largely measurement noise.
- **Simpler models beat the neural network.** With 470 training pairs and a weak signal, a random forest (−5.6%) and even a linear model (−3.5%) outperform the MLP (−2.7%). The extra flexibility of the network does not pay off at this sample size.
- **Gains follow the disease.** The largest improvements are in temporal and parietal regions where Alzheimer's tau accumulates early.
- **More inputs did not help.** For the random forest, adding amyloid and demographics changed nothing (MAE 0.0899 in all three cases): the forecast is driven by current tau and the time to the next scan. For the MLP, the extra inputs made it slightly worse, since with 470 training pairs they add more variance than signal.
- **The hardest groups to forecast** are subjects under 60, APOE4 homozygotes and AD patients. Errors there are about 1.6× higher for both the model and the baseline. These groups change faster and less predictably, and each has only 10–22 subjects. Prediction error does not differ by sex.

Regional prediction error of the MLP (lighter colours = larger error):

<p align="center">
  <img src="docs/figures/brain_mae_cortical.png" alt="Cortical map of MLP prediction error" width="480">
  <img src="docs/figures/brain_mae_subcortical.png" alt="Subcortical map of MLP prediction error" width="420">
</p>

The 20 regions where the model improves most on the baseline:

![Per-region MAE, model vs baseline](docs/figures/region_mae.png)

![MAE by age group, sex and APOE4](docs/figures/subgroup_mae.png)

## Project structure

```
Alzheimers-Brain-Tau-Forecast/
├── notebooks/
│   ├── neuro_tau_pipeline.ipynb   # end-to-end analysis (Colab friendly)
│   └── model_comparison.ipynb     # MLP vs ridge, random forest and baselines
├── scripts/
│   └── run_nested_cv.py           # command-line version of the full study
├── src/neurotau/
│   ├── regions.py                 # 80-region definition, ggseg label mapping
│   ├── data.py                    # load + merge tau, amyloid, ADNIMERGE
│   ├── features.py                # consecutive-visit pairs, feature sets
│   ├── model.py                   # Keras MLP, ridge, random forest, baselines
│   ├── cv.py                      # subject-level nested cross-validation
│   ├── evaluation.py              # MAE, baseline comparison, subgroups
│   ├── plotting.py                # cohort, region and subgroup figures
│   └── synthetic.py               # fake data with the ADNI layout, for testing
├── tests/
│   └── test_pipeline.py
├── pyproject.toml
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/haneenalfauri/Alzheimers-Brain-Tau-Forecast.git
cd Alzheimers-Brain-Tau-Forecast
pip install -e ".[keras,brain,dev]"
```

**Without ADNI access:** run the whole pipeline on synthetic data with the same table layout. The numbers mean nothing biologically; this run only shows that the code works.

```bash
python scripts/run_nested_cv.py --synthetic --backend sklearn --quick
pytest
```

**With ADNI access:** put the three CSV files in `data/` (ignored by git), then:

```bash
python scripts/run_nested_cv.py \
    --tau data/UCBERKELEY_TAUPVC_6MM_14Feb2024.csv \
    --amyloid data/UCBERKELEY_AMY_6MM_17Feb2024.csv \
    --adnimerge data/ADNIMERGE_17Feb2024.csv \
    --out results/
```

The script writes the ablation table, per-region and per-subgroup errors, the selected hyperparameters for each outer fold, and figures to `results/`. On Google Colab, open the notebook, install the package from the first cell, and point `DATA_DIR` at your Drive folder.

## Limitations and next steps

- **Signal-to-noise.** Larger composite regions (e.g. Braak-stage meta-ROIs), more regularisation, or a linear multi-output model are natural next comparisons given how close the results are to the baseline.
- **Small, imbalanced subgroups.** Few subjects are under 60 or carry two APOE4 copies, so subgroup estimates are uncertain.
- **Short follow-up.** Most subjects have 2–3 tau scans, so each subject contributes only a few transitions.
- **Measurement noise.** Test–retest variability of tau-PET SUVR is of the same order as the annual change in many regions. A noise model, or targets averaged over larger regions, would help separate signal from noise.
- **Spatial structure is ignored.** The MLP treats regions as independent inputs. Graph-based models on structural connectivity, or network-diffusion priors, are a natural next step, given that tau spreads along connected pathways.
- **Fourier feature mapping** of the inputs, to help the network capture sharper, non-smooth changes.

## Acknowledgements

Data used in this project were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database ([adni.loni.usc.edu](https://adni.loni.usc.edu)). The investigators within ADNI contributed to the design and implementation of ADNI and/or provided data but did not participate in the analysis or writing of this work. A complete listing of ADNI investigators can be found at [ADNI_Acknowledgement_List.pdf](http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf). ADNI's full funding acknowledgement is given in the [ADNI manuscript citation guidelines](https://adni.loni.usc.edu/wp-content/themes/adni_2023/documents/ADNI_Manuscript_Citations.pdf).

Regional tau and amyloid SUVRs were produced by the UC Berkeley ADNI PET core; the processing methods are described in the documents distributed with the `UCBERKELEY_*` tables on LONI. Brain maps are drawn with the Python port of [ggseg](https://github.com/ggseg).

## License

Code is released under the [MIT License](LICENSE). Use of ADNI data is governed by the ADNI Data Use Agreement.
