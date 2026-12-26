# Mazda3 curve comparison

The comparison is off by default and only available for the MAZDA_3_2019 torque interface. The existing tune always controls steering. The separate comparison process has no publisher or CAN transport.

## In the car

While parked, go to **Driving Controls → Vehicle Settings → Compare blended curves** and confirm. The manager starts the comparison on the next drive when the vehicle matches. Return to the same page after parking to see the last summary or turn the comparison off. The setting persists across drives.

The first second of each uninterrupted active stretch is excluded. Prediction error compares the speed-only and blended fits to the same post-limit steering observations. Command difference is the RMS difference between the proposed and actual requested steering. Opposite requests count only when both magnitudes exceed 0.05. These are normalized command comparisons. The vehicle's response to the proposed command remains unknown.

The managed process stores one bounded summary beside the Params namespace, updated once a minute and on normal exit. It retains no individual frames, routes or locations. The summary remains visible after switching off until another comparison replaces it. This process is separate from the standalone CSV tool.

## Standalone replay or bench comparison

In the built checkout with the StarPilot environment active, run the following alongside a compatible replay or bench feed. Stop with Ctrl+C. The CSV contains vehicle telemetry and should stay private.

```sh
python -m openpilot.starpilot.car.mazda.curve_shadow > mazda-shadow.csv
```

A header without data means the comparison is waiting for valid, active samples. The carParams stream can take 50 s. The subscriber requires the 2019 Mazda3 torque interface, valid CAN and calibrated pose, fresh vehicleParameters and a healthy steering state. Driver override, disengagement, invalid input and gaps clear state. The observer uses the latest available messages at carState cadence. The slower pose measurement can be repeated. This is a host-tested comparison tool. Device latency, hardware and closed-course behavior remain unverified.

## Reading the columns

- The wheel and both acceleration columns use positive left. Observed acceleration is speed times negated calibrated device yaw rate. Target is negated requested curvature times speed squared. Steering values are normalized software commands.
- `requested` and `post_limit` are StarPilot's outputs. Only these columns read steering commands.
- `prediction` describes recorded steering at the observed acceleration. Compare it with `post_limit`. The wheel weights `turn_weight` and `unwind_weight` use 100 ms of wheel travel relative to the signed vehicleParameters.angleOffsetDeg. An increase in absolute angle is entry. A decrease is unwinding. Each weight ramps over 1–6 mrad and is filtered with a 45 ms time constant. The unused weight goes to the pooled curve.
- `proposed` is a separate closed-loop candidate. It evaluates target acceleration and uses measured acceleration as feedback. Entry or exit feedforward needs agreement between wheel motion and the change in target magnitude. Its two effective weights sum to at most 0.55. The rest stays pooled. The candidate has bounded integral action, limited output rate and increased proportional gain at low speed. The preview option is for simulation with a known preview horizon. The subscriber uses StarPilot's shaped current request directly.
- All three curve banks use the same eight speed anchors in m/s. Cubic smoothstep interpolates the outputs and holds the nearest endpoint outside the anchors. The highest anchor had insufficient training routes and no test observations. It uses the shared fallback.

The coefficients came from a single vehicle's post-limit output against observed acceleration. The signed unwinding component has negative center slope at six anchors. StarPilot's stock lookup maps a different, friction-compensated PID variable and supplies an inverse for PID limits. Substituting these coefficients into that lookup would invalidate its inverse.

## Validation scope

The fixed 18-route replay has 231,227 valid pairs. Prediction RMSE was 0.22202 for the pooled speed blend, 0.21354 for hard motion selection and 0.21172 for smooth motion selection. Across 226,019 contiguous 50 ms pairs, the 99th percentile absolute prediction step fell from 0.22786 with hard selection to 0.12333 with the smooth blend. This measures log fit, not control accuracy.

The candidate was compared with a simulation port of the fork's generic Mazda torque controller at 100 Hz. Each assist scale used 45 additional 18-second scenarios with seeds 98133519–98133521. The cases included quiet and disturbed straights, turn exits, S-curves and reversals in three speed bands. Both controllers got the same 500 ms preview. The simulator used dry roads, no sensor noise or dropouts and two uncalibrated steering scales.

| Assist scale | Reference yaw RMSE (rad/s) | Candidate yaw RMSE | Reference RMS jerk (m/s³) | Candidate RMS jerk | Flagged runs, reference / candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 0.02644 | 0.01804 | 3.110 | 1.033 | 9 / 4 |
| Unity | 0.15122 | 0.20972 | 17.908 | 14.176 | 36 / 35 |

A run is flagged for yaw error above 0.1 rad/s in magnitude, excessive wheel rate or reaching lock. The candidate newly failed two medium-speed reversals on the native scale. Tracking deteriorated on the higher-assist unity scale. These results do not support actuation.

Run the focused tests from the repository root with the project's Python environment.

```sh
python -m pytest openpilot/starpilot/car/mazda/tests/test_curve*.py
```
