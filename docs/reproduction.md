# Reproduction and release metadata

From the repository root in a Python environment:

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python scripts/diagnostics/plot_release_figures.py
    python scripts/diagnostics/plot_magnitude_reconstruction.py

PNG and SVG editions are in [results/figures](../results/figures). Figure regeneration uses committed aggregates.

The [sensor maps](../results/figures/sensor_performance_maps.png) place real supported recall and simulated pressed-entry magnitude MAE on the verified physical edges. Both real recall panels use the same 0–1 color scale. Magnitude MAE uses kΩ on a separate scale.

The local verification environment used Python 3.10.15, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.1, Matplotlib 3.10.3, openpyxl 3.1.5, joblib 1.5.1 and PyTorch 2.13.0+cpu. Requirements list dependencies separately from this verified environment.

The response trace transcribes the saved calibration-transfer audit for S2, S14 and S19. Phase is computed from the saved parallel-RC parameters at 100 kHz. Prediction summaries aggregate paired N7-B test predictions on truly pressed entries. Errors are raw prediction minus truth. Each bin uses the mean actual value and the mean and 10th–90th percentiles of predictions. The released tables contain aggregate statistics.

Holders of the frozen prediction archives can recreate the two regression tables with the private-artifact summarizer:

    python scripts/diagnostics/summarize_frozen_predictions.py --load-predictions LOAD.npz --magnitude-predictions MAGNITUDE.npz --output-dir summary_check

The load archive must contain truth_binary, truth_load_kg and raw_load_kg. The magnitude archive must contain truth_binary, truth_delta and predicted_delta. Each field is a test-sample by 19-sensor array.

The real feature-shift summaries support pooled comparisons. Public per-feature distributions and per-pair feature records are unavailable. The study supplies no sensitivity-retention benchmark for the selected pairs and no independent real intrinsic-impedance targets.

See [methodology](methodology.md) for private input formats and entry points. Historical input names and schema keys in the loaders identify original private artifacts. Pass these files through the supported path arguments. Calibration-dependent generation and auditing require the companion project directories in their documented relative layout. Exact paired magnitude reproduction requires the frozen dataset and split identities and the baseline run directory.

## Recommended GitHub metadata

- Name — Physics-Based-Impedance-Simulation-and-Sim-to-Real
- About — Physics-based impedance network simulation, multi-task CNN reconstruction, and experimental assessment of simulation-to-real transfer for distributed sensor networks.
- Topics — impedance-sensing, sensor-networks, nodal-analysis, inverse-problems, multi-task-learning, sim-to-real, pytorch, scientific-computing
