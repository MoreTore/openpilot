# Mazda3 directional curve replay

These desktop diagnostics read two local Parquet tables per drive. They have no connection to the car, its settings or the controls loop. The purpose is to test whether two speed-dependent curves and a software friction adjustment explain recorded interceptor observations better than the original or centered feedforward.

## Run locally

Python 3.12 with NumPy, SciPy, pandas, PyArrow and Matplotlib is sufficient. Run from this directory. The unit tests generate their own temporary signals.

```sh
python -B -m unittest -v checks
```

For a private archive, replace the example drive labels with distinct trips. Keep the inputs, tables and results outside the repository. Each input label needs a matching pair of files. Use drives with the same firmware, delay and friction regime for the fit and score. Inspection of historical incidents does not count as a prospective test.

```sh
python -B prepare.py /path/to/archive /tmp/tables A B C D E
python -B compare.py fit /tmp/tables /tmp/results A B C
python -B compare.py score /tmp/tables /tmp/results D E
python -B plot.py /tmp/tables /tmp/results A B C D E
python -B events.py /path/to/archive/E-ctrl.parquet /tmp/results/fit.json --interval 40 42 --interval 100 102
```

Use a new output directory for each study. The fitter performs whole-drive cross-validation, then writes frozen parameters and input hashes. Scoring rejects an overlapping drive ID or a byte-identical training table. Users must keep fragments of any one trip in a single split. The event comparison requires centered v1 data. Its intervals are start-inclusive and end-exclusive, in seconds from the start of the same clock used by the input tables.

## Input contract

Supply decoded, ascending, unique monotonic timestamps in seconds, relative to a common origin in each drive. Engineering signs are positive left. Keep unavailable samples missing.

* `A-ctrl.parquet` contains approximately 100 Hz controller history. Required columns are `t, speed, angle, off, plan, gyro, bank, f, req, recon, delay, clean, quiet, sat`. Speed is m/s. Steering-wheel angle and live offset are degrees. Plan is minus the final curvature request times speed squared. Gyro is minus yaw rate times speed. Bank is minus 9.81 times estimated roll in radians. The three accelerations and signed native feedforward F are in m/s². Request and its independent PID reconstruction use normalized Mazda output. Delay is the logged lateral delay in seconds. Boolean masks identify valid active torque control without driver press or steering fault, no signal or lane change, and saturation, respectively.
* Centered recordings also require timestamp-matched `corr, ok, ramp, mode` for applied left-positive correction, valid features, ramp fraction and diagnostic version 1. Use `p, i, der` for event replay, positive left in the same pre-lookup units as F. Optional `driver` is the raw steering sensor channel and `ld` is the live lag estimate.
* `A-ti.parquet` contains `t, ti, host, clean` on the actual TI2 report clock. TI is the median of validated secondary Hall offsets reconstructed from healthy, sequential 0x24B, 0x74B and 0x74C frames divided by 8000. Host is the nearest valid 0x249 send 22 ms earlier within 8 ms, normalized identically. The clean flag is the matched controller eligibility. Never use host or requested output as a missing TI value. These observations measure electrical offset. Shaft torque in Nm is unavailable.

## Reading the outputs

* `direction.csv` measures the directional half-gap in the observed data at several response alignments. It compares positive versus negative wheel travel greater than 4 mrad over 100 ms after subtracting live offset. Each matched drive, speed and signed acceleration cell requires five reports in both directions. Cell weights equal the smaller count. Speed cells span 5 m/s and acceleration cells span 0.1 m/s² of gyro minus bank. This diagnostic uses later sensor observations only for retrospective analysis.
* `delays.csv` summarizes correlations of filtered signal changes with yaw rate changes in separate eight-second windows. Fresh yaw samples are detected by value changes. Both signals are resampled at 20 Hz and smoothed symmetrically. Gaps over 120 ms for yaw or 81 ms for TI exclude the window. Correlation peaks over 0–800 ms vary with smoothing, excitation and feedback. These are effective response times. The fit does not retime StarPilot's controller.
* `curves.csv` and `curves.png` show mathematical phase endpoints under level, centered conditions. The fit adds a piecewise linear adjustment before the Mazda nonlinear lookup. It interpolates speed and blends phases using a continuous function of current planned acceleration and its change in 300 ms. The intercept is zero. Curve slopes are constrained separately for each phase. Observed hysteresis includes friction, actuator behavior, feedback and delay. Copying the shape of a measured point cloud directly into feedforward would confound these effects.
* `fit.json` has the speed and acceleration knots and fitted coefficients. The split model stores build-up followed by let-down, each in speed-major order with three segment slope adjustments per speed. The last coefficient is a fractional change to the existing friction term. `split_fixed` has no friction coefficient. The friction proxy uses base F minus plan plus bank. In the full-weight range the effective software value is 0.33 times one plus the fractional change. This is an empirical replay coefficient. The residual already contains the recorded tracking-error response, so it cannot independently identify physical friction.
* `cv.csv`, `friction_folds.csv` and `test.csv` compare the two original baselines with friction-only, shared-curve, split-curve and fixed-friction split fits. Baselines use the same recorded tracking error. Fitting downweights large residuals, balances drives, weights higher demand and excludes large request-to-host and host-to-TI mismatches. Scoring keeps valid matches even when limited. One TI report matches at most one control tick, near 32 ms later within 7 ms.
* `events.py` isolates each fitted term on top of recorded feedback. It reports pre-limit requests and leaves the original P, I, D and sensor history fixed. A closer match to recorded steering can reproduce an unwanted steering action. These checks cannot determine lane position, stability, EPS behavior or the safety of an actual steering change.
