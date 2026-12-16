# Chaos Lab: when does a double pendulum stop being predictable?

Two connected arms have a simple geometry and surprisingly hard motion to predict. Chaos Lab fits a two-link mechanical model to real recordings and checks short forecasts on six separate experiments. A browser replay and an idealized simulation let you see the difference between **forecast error** and **sensitivity to initial conditions**.

![Forecast error across five horizons on six held-out recordings](docs/forecast.png)

## Results on real motion

| Forecast horizon | Keep angles fixed | Keep angular velocity fixed | Fitted rigid-body model |
|---:|---:|---:|---:|
| 0.05 s | 30.64° | 4.97° | **2.86°** |
| 0.10 s | 55.33° | 17.27° | **11.26°** |
| 0.25 s | 84.78° | 68.38° | **62.29°** |
| 0.50 s | **81.04°** | 85.91° | 82.28° |
| 1.00 s | **64.33°** | 90.26° | 91.33° |

Metric: mean absolute wrapped angular error across both arms and all origins within each run, then an equal-weight mean across the six held-out runs. The rigid-body model's mean at 0.10 s is lower than the constant-velocity baseline in all six runs. At 0.50 s it no longer beats keeping the angles fixed on the aggregate. The outcomes are specific to these recordings and starts; they don't establish a universal prediction horizon.

## Explore

Download or clone the repository, then open `docs/index.html` in a browser. The French interface works offline. Choose **Simulation** for two starts separated by 0.1° in the upper link, or **Mesures IBM** for 18 clips of model predictions against marker-derived angles. Use the time slider to scrub or play the two motions together. Measured clips play at quarter speed. Their displayed tip error is normalized by total link length; it is a different metric from the angular table above.

In the idealized high-amplitude case, the simulated tips first separate by 10% of total link length at the 2.95 s sample. With a small swing, they stay below that same threshold through the 4 s window. Both use the same perturbation, lengths and gravity. Halving the integration step preserves the first threshold sample in the high-amplitude case. Individual positions are sensitive to numerical perturbations too; the animation is one trajectory pair, not a general Lyapunov estimate.

## Reproduce

Python 3.10+. FFmpeg is needed only if exporting a video.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python -m chaoslab.study --download
OPENBLAS_NUM_THREADS=1 python -m chaoslab.demo
python -m chaoslab.figures
```

The downloader verifies each CSV against the committed SHA-256 manifest. Use `--data PATH` to read the same files from another location. `results/forecast_metrics.csv` holds aggregate and min–max run scores, `results/trial_metrics.csv` breaks them down by arm and run, and `results/forecast_errors.csv` contains signed origin-level errors. The min–max range describes these runs; it is not a confidence interval. `results/simulation.json` holds integration checks. The original CSVs are downloaded locally, not committed.

## Design

- **Data:** 21 manually launched experiments, 378,099 frames at 400 Hz. The original article names coordinates for the pivot, elbow and tip. We compute absolute link angles as `atan2(dx, dy)` in image coordinates. This differs from the paper's relative second angle and its official split, so the scores are not directly comparable to the paper's LSTM benchmark.
- **Split:** six whole runs (3, 6, 10, 13, 16, 19) for testing, the other 15 for fitting. Forecasts start every 0.50 s from 0.20 s wherever one full second remains (532 origins). The angle-hold baseline repeats the last raw angle. The other two models share the same angle and velocity estimate from the latest 17 frames (40 ms from first to last). No future measurements enter that estimate or the rollout. Adjacent origins within a run are correlated, and windows can overlap.
- **Mechanics:** the state is two absolute angles and two angular velocities. With unit lower-link effective inertia, the symmetric mass matrix has diagonal terms `a, 1` and off-diagonal `b cos(q1-q2)`. Gravity gives `g1 sin(q1), g2 sin(q2)`, and viscous damping applies at the base and between links. The fit minimizes robust acceleration residuals on smoothed training runs only and constrains `a > b²`. These are effective coefficients, not independent measurements of masses or friction. Fixed-step fourth-order Runge–Kutta advances the test forecasts at 400 Hz.
- **Sensitivity:** a separate conservative point-mass model (0.250 m and 0.1925 m links, equal masses, 9.81 m/s²) starts from rest at (145°, 165°) and (8°, 12°), with +0.1° to the first angle in each comparison. It is not fitted to the IBM rig. The high-amplitude run repeats at half the time step to check the chosen separation threshold. The full four-second path is illustrative.

## Data credit

Alexis Asseman, Tomasz Kornuta and Ahmet S. Ozcan, IBM Research, [*Learning beyond simulated physics*](https://openreview.net/references/pdf?id=BJNd4pa07). CSVs are fetched from a [pinned mirror](https://github.com/erwincoumans/tiny-differentiable-simulator/tree/8381b8c9ad7f0a959548e4982eb8a63431a842d2/data/ibm-double-pendulum). The observed replay angles in `docs/data.js` are modified data: selected and downsampled marker windows converted to absolute angles. Those observed values are under the [Community Data License Agreement, Sharing, Version 1.0](docs/LICENSE-IBM.pdf); the notice is included with the data and in the viewer.
