# Physics-Based Simulation and Sim-to-Real Learning for Impedance Sensor Networks

Distributed impedance networks can provide spatial sensing without routing a separate readout channel to each sensing element. Each boundary measurement responds to multiple internal elements, so different loading configurations can produce similar observations. Measuring all node pairs also increases acquisition time and switching requirements. This study asks what a reduced set of boundary measurements can recover, and how well a model trained on physics-based simulations transfers to real measurements.

## Key findings

- On 2,990 paired simulation test samples, the N7-B load and magnitude models achieved Micro-F1 of **0.911** and **0.909**, respectively. Exact-match accuracy was **0.322** and **0.305**.
- The magnitude CNN had higher signed-change MAE than the global training median at **13 of 19** pressed counts. Negative reconstructed magnitudes exposed a separate physical-validity failure.
- The highest observed real-data Micro-F1 was **0.661**, with compensation and a measured unloaded reference. The available conditions do not isolate compensation from reference choice. Real intrinsic magnitudes were unavailable for independent validation.

## Physical network and measurement reduction

The network has 14 accessible nodes and 19 physical sensor edges. The full configuration provides 91 unordered boundary pairs. **N7-B** is the even-node seven-node configuration, and **K11** denotes the 11 selected measurement pairs. N7-A is the corresponding odd-node configuration. Pair reduction is an acquisition constraint, and the diagram makes no claim about information retention or optimality.

<p align="center"><img src="results/figures/network_topology.png" alt="Physical sensor network, full measurement configuration, and reduced N7-B paths" width="800"></p>
<p align="center"><em>Figure 1. The two-row hardware arrangement and verified S1–S19 connectivity (solid blue), with all 91 candidate boundary pairs and the 11 N7-B paths shown separately (dashed orange). Each sensor edge has its own intrinsic impedance. A measurement between two nodes probes the equivalent impedance of the connected network.</em></p>

**Status: completed research exploration / archived.** The repository preserves the implementation, principal results, and negative findings for transparency and reproducibility. It does not claim experimentally validated quantitative intrinsic-impedance reconstruction.

## Research objectives

1. Classify the pressed/unpressed state of each of 19 sensors.
2. Regress continuous applied load in kilograms in the original dual-task model.
3. Test signed relative intrinsic-impedance magnitude change as an alternative regression target.
4. Diagnose simulation-to-real transfer, parasitic compensation, and unloaded-reference alignment.

## Physics-based forward and inverse problems

Sensor $s$ is modeled as a parallel resistance $R_s$ in ohms and capacitance $C_s$ in farads, evaluated at frequency $f$ in hertz. With imaginary unit $j$, its intrinsic impedance is

$$
Z_s=(1/R_s+j2\pi f C_s)^{-1}.
$$

Let $A$ be the $13\times19$ incidence matrix after grounding node 14. Let $b_p$ be the reduced incidence vector for pair $p$, representing unit current injection at one endpoint and extraction at the other. The grounded nodal admittance matrix $Y$, node voltages $v_p$, and boundary impedance $Z_p^{\mathrm{bdry}}$ satisfy

$$
Y=A\,\mathrm{diag}(1/Z_1,\ldots,1/Z_{19})A^{\mathsf T},
\qquad Yv_p=b_p,\qquad Z_p^{\mathrm{bdry}}=b_p^{\mathsf T}v_p.
$$

The generator uses a fixed 100 kHz unloaded calibration. It samples continuous applied load mass in kg, then transfers fitted normalized resistance and capacitance responses from five sensors characterized at 5 kHz. Load labels are masses. Conversion to gravitational force would require multiplying by gravitational acceleration and reporting newtons.

The inverse models use the selected boundary impedances and their unloaded references $Z_{p,0}^{\mathrm{bdry}}$. For $r_p=Z_p^{\mathrm{bdry}}/Z_{p,0}^{\mathrm{bdry}}$, the input for pair $p$ is $[|r_p|,\sin(\arg r_p),\cos(\arg r_p)]$. The frozen training-partition means and standard deviations scale the three channels. Both independently trained CNN variants map the 11 × 3 input to 19 state logits and 19 regression outputs. One head estimates applied load mass. The alternative head estimates the signed relative intrinsic magnitude change.

The signed magnitude target is

$$
\Delta_s = \frac{|Z_s|-|Z_{s,0}|}{|Z_{s,0}|}.
$$

Here, $Z_s$ is the intrinsic complex impedance of sensor $s$, $Z_{s,0}$ is its unloaded reference, and $\Delta_s$ is the signed, dimensionless magnitude change. The target was used without clipping. The experimental model used an unconstrained linear output, which also permitted physically invalid predictions with $1+\hat{\Delta}_s<0$.

$$
\widehat{|Z_s|}=|Z_{s,0}|(1+\hat{\Delta}_s).
$$

Here $\hat{\Delta}_s$ is the raw CNN output. A value below $-1$ implies a negative reconstructed magnitude. These outputs are counted as invalid and retained in error calculations.

<p align="center"><img src="results/figures/research_workflow.png" alt="Simulation training and frozen experimental inference workflow" width="1000"></p>
<p align="center"><em>Figure 2. The upper branch generates simulation inputs and labels, fits separate load and magnitude CNNs, and evaluates held-out simulation data. The lower branch maps real measurements into the same feature representation and applies saved weights and thresholds. The experimental branch evaluates classification and output plausibility.</em></p>

<p align="center"><img src="results/figures/simulated_sensor_response.png" alt="Simulated resistance, capacitance, intrinsic magnitude and phase versus load mass" width="800"></p>
<p align="center"><em>Figure 3. Saved 100 kHz simulated responses for S2, S14 and S19, including their unloaded values at zero mass. Resistance and magnitude are in kΩ on logarithmic scales, capacitance is in pF, and phase is calculated in degrees from the simulated parallel-RC parameters. The curves use shared normalized 5 kHz response information transferred to sensor-specific calibrations.</em></p>

## Method summary

- 14 nodes and 19 physical sensor edges.
- 91 candidate boundary impedance measurements.
- N7-B selection of 11 boundary pairs.
- Input tensor: `11 × 3` per sample.
- Features: `|Z|/|Z0|`, `sin(angle(Z/Z0))`, and `cos(angle(Z/Z0))`.
- Dataset: 20,000 simulated samples, including 19,975 loaded and 25 unloaded samples.
- Loaded samples contain between 1 and 19 simultaneously pressed sensors.
- Shared residual 1-D CNN: channels `3 → 64 → 128 → 256`, GroupNorm, ReLU, pooling, and two `256 → 64 → 19` heads.
- Exact duplicate 91-dimensional inputs are assigned atomically to a single partition.
- Model checkpoints and classification thresholds are selected using simulation validation data only.
- Real-data evaluation freezes both neural networks and their thresholds.

See [docs/methodology.md](docs/methodology.md) for the complete data, splitting, training, compensation, and reproducibility description.

## Simulation classification results

Both frozen N7-B models were evaluated on identical simulation test samples for every pressed-sensor count from 1 through 19. The magnitude-regression target did not consistently improve classification over the original load-regression model.

- One pressed sensor was classified perfectly by both models.
- Counts 5–13 were the most difficult region, with Micro-F1 generally around 0.83–0.90.
- Micro-F1 rose again near 19 pressed sensors, partly because positive labels dominate those samples.
- Exact Match Accuracy was extremely low for several intermediate counts even when Micro-F1 remained high.

Selected magnitude-model results:

| Pressed sensors | Micro-F1 | Exact Match Accuracy |
|---:|---:|---:|
| 1 | 1.000 | 1.000 |
| 4 | 0.953 | 0.744 |
| 6 | 0.874 | 0.252 |
| 10 | 0.827 | 0.025 |
| 14 | 0.892 | 0.000 |
| 19 | 0.999 | 0.954 |

<p align="center">
  <img src="results/figures/simulation_classification.png" alt="Paired classification performance across 1–19 pressed sensors" width="820">
</p>
<p align="center"><em>Figure 4. Paired simulation classification across 1–19 simultaneously pressed sensors. Both models use the same test samples. Exact match is lowest for intermediate counts, even where Micro-F1 remains high.</em></p>

The complete paired table is available in [classification_metrics_by_pressed_count_1to19.csv](results/simulation/classification_metrics_by_pressed_count_1to19.csv).

### Continuous-load estimation

<p align="center"><img src="results/figures/load_prediction_diagnostics.png" alt="Held-out simulation load prediction diagnostics" width="900"></p>
<p align="center"><em>Figure 5. Errors in kg for raw load estimates on truly pressed test entries. The left panel gives MAE, RMSE and mean signed residual by pressed count. The right panel compares conditional mean predictions with the identity line. Vertical ranges are the 10th–90th percentiles of predictions within each true-mass bin. Low masses tend to be overestimated and high masses underestimated.</em></p>

## Intrinsic magnitude reconstruction

The magnitude CNN failed to outperform the deployable global training-set median in **13 of 19** pressed-count conditions. It performed better primarily at one pressed sensor and at counts 15–19, while counts 2–14 generally favored the constant median.

The unconstrained output produced negative reconstructed magnitudes in many simulation entries. Relative errors were also very large because some simulated pressed magnitudes approach zero. These results do not demonstrate useful quantitative intrinsic-magnitude reconstruction.

<p align="center">
  <img src="results/magnitude/magnitude_reconstruction_performance_1to19.png" alt="Magnitude model and constant baselines across 1–19 pressed sensors" width="820">
</p>
<p align="center"><em>Figure 6. Pressed-entry reconstruction over all 19 counts. The top panels compare signed-change MAE (dimensionless) and reconstructed-magnitude MAE (kΩ) with the global training-set median predictor. The CNN has higher signed-change MAE for 13 counts. The bottom panel reports the percentage of raw CNN outputs implying negative magnitude.</em></p>

<p align="center"><img src="results/figures/magnitude_prediction_diagnostics.png" alt="Raw magnitude prediction errors and conditional prediction spread" width="900"></p>
<p align="center"><em>Figure 7. Raw signed-change errors and conditional prediction spread for truly pressed test entries. Points give means within true-value bins and vertical ranges give the 10th–90th prediction percentiles. A classifier can separate pressed from unloaded states even when it cannot resolve differences among the small magnitudes of pressed sensors.</em></p>

See [magnitude_metrics_by_pressed_count_1to19.csv](results/magnitude/magnitude_metrics_by_pressed_count_1to19.csv) for signed-change, reconstructed-ohm, relative-error, and invalid-prediction metrics.

## Frozen-model real-data validation

The diagnostic archive contains 804 real 100 kHz samples with all 91 boundary pairs. Measured configurations cover 1–11 pressed sensors; counts 12–19 were not measured. Counts 7 and 11 contain only one sample and are not statistically representative.

Three preprocessing conditions were evaluated without training, fine-tuning, or real-label threshold selection:

| Condition | Original N7-B Micro-F1 | Magnitude N7-B Micro-F1 |
|---|---:|---:|
| Raw + simulation reference | 0.321 | 0.346 |
| Compensated + simulation reference | 0.179 | 0.164 |
| Compensated + real reference | 0.631 | 0.661 |

<p align="center">
  <img src="results/figures/real_classification.png" alt="Both frozen models under the three preprocessing conditions" width="950">
</p>
<p align="center"><em>Figure 8. Micro-F1, Macro-F1 and exact match over 804 real samples for both frozen models. Compensated data paired with the measured unloaded reference score highest. The raw and measured-reference combination was unavailable, so the independent contribution of compensation cannot be determined.</em></p>

The compensated real-reference condition was best, but remained far below simulation performance and showed strong sensor-specific failures. The independent contribution of parasitic compensation cannot be determined because the raw + real-reference condition was not evaluated.

<p align="center">
  <img src="results/figures/real_sensor_performance.png" alt="Real per-sensor precision and recall for both models" width="820">
</p>
<p align="center"><em>Figure 9. Per-sensor precision and recall for both frozen models using compensated inputs and a measured unloaded reference. Performance varies substantially across sensors. The count-stratified companion figure marks conditions with a single test sample using open symbols.</em></p>

See the [count-stratified real classification figure](results/figures/real_classification_by_count.png).

<p align="center"><img src="results/figures/feature_domain_shift.png" alt="Percentage of features and samples outside the simulation range" width="760"></p>
<p align="center"><em>Figure 10. Fraction of features and of samples outside the simulation 0.5th–99.5th percentile envelope. Referencing compensated measurements to the measured unloaded state gives the closest feature overlap and coincides with better classification. These pooled diagnostics do not isolate a causal mechanism or establish de-embedding accuracy.</em></p>

The compensated real reference differed from the simulation reference by a relative L2 distance of 0.927. Under compensated + real reference, only 1.44% of feature components were outside the simulation 0.5–99.5% interval, compared with 55.39% for compensated + simulation reference. This shows that reference alignment strongly changes feature-domain overlap; it does not prove physical de-embedding accuracy.

No independent real intrinsic-impedance ground truth is available. Real magnitude outputs are therefore consistency diagnostics only; no real magnitude MAE or RMSE is claimed.

## Physical limitations

- Continuous-load behavior transfers normalized resistance/capacitance response information measured at 5 kHz to calibrated unloaded baselines at 100 kHz. This frequency transfer is not independently validated.
- The 20,000-sample dataset is mathematically consistent with its implemented grounded nodal forward model, but it is not experimentally validated quantitative 100 kHz ground truth.
- Some simulated intrinsic magnitudes approach zero under load.
- The final calibrated dataset excludes parasitic admittance.
- The historical parasitic calibration is a 91-path parallel-admittance approximation. Its file does not embed pair labels; ordering follows project code lineage.
- After inverse compensation, 23.42% of real boundary entries had nonpositive real inferred intrinsic admittance.
- Real measurements exhibit substantial reference, sensor, and feature-domain shift.
- Private source measurements, calibration files, synthetic datasets, and checkpoints are intentionally excluded from Git.

## Repository contents

```text
scripts/
  simulation/     calibrated dataset generator and shared response/forward model
  training/       original and magnitude N7-B training plus inference definitions
  diagnostics/    physics audit, frozen-result analysis, and figure generation
  validation/     frozen real-data compensation/reference diagnostic
results/
  figures/        release figures in PNG and SVG
  simulation/     paired classification tables and figure
  magnitude/      magnitude/baseline table and figure
  real_validation/ compact real metrics, diagnostics, and figures
docs/
  methodology.md
  reproduction.md
tests/            public integrity checks
```

Use the organized entry points in the methodology guide. The root-level inference module and historical generation and training entry points remain available for compatibility. Supply external inputs where defaults refer to the private project layout.

## Reproduction boundaries

The public summaries support figure regeneration and integrity checks. Generating datasets, training models, and running real validation require external inputs. See [methodology](docs/methodology.md) for those inputs and [reproduction](docs/reproduction.md) for environment setup, public checks, figure commands and proposed release metadata.
