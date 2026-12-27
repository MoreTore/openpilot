# Mazda3 Centered Feedforward

The vehicle settings toggle selects the original or experimental StarPilot torque tune for the next drive. It defaults to Off. The settings owner revalidates parked status, vehicle capability, confirmation and the saved value when committing a change. Manager snapshots the preference before starting onroad services. The snapshot is bound to the device boot and retired on the next confirmed offroad transition. A restart of controlsd or manager during the same onroad session uses the same snapshot. Only the torque-mode Mazda3 Gen2 fingerprint `MAZDA_3_2019` (Mazda3 2019–24 in this fork) with the StarPilot controller can consume it.

## Calculation

The research coordinate is left-positive. At each lateral control tick use `plan = -desiredCurvature * vEgo²` in m/s², `bank = -9.81 * vehicleParameters.roll` in m/s², and the raw `vehicleParameters.angleOffsetDeg` in steering-wheel degrees. Roll is in radians. The plan is the final rate- and curvature-limited plan published by controlsd. It is available before the PID call.

Use causal exponential filters `y += -expm1(-dt / tau) * (x - y)` with monotonic elapsed seconds. The time constants are 0.2 s for plan, 0.4 s and 4 s for bank, and 0.4 s and 10 s for offset. Each new valid block seeds the filters with its first sample.

Let `s = (clip(vEgo, 10, 25) - 18) / 8` and `g = bankSlow² / (bankSlow² + 0.15²)`. The table gives the feature order and frozen coefficients.

| Feature | Coefficient |
|---|---:|
| Filtered plan | 0.2814988998652855 |
| Fast bank | -0.24532706378404032 |
| Slow bank | 0.34512086438551504 |
| Fast offset | 0.14369171127610503 |
| Fast minus slow offset | -0.04136142711831925 |
| Slow offset × s | 0.20499599515894568 |
| g | 0.20214765494379403 |
| g × s | 0.26305385840101303 |

The clipped dot product is bounded to ±0.60 m/s². Multiply it by a linear 0.65 s startup ramp and by the speed envelope interpolated through (10, 0), (12, 1), (33.5, 1), and (35, 0), with speed in m/s. The applied correction is subtracted from right-positive native feedforward after its existing friction term, before PID clipping and the original nonlinear lookup. The lookup approximates `0.3 * tanh(2.3 * x) + 0.134 * x`, and the final request negates the lookup output. Steering actuation goes through the existing Mazda and TI2 command path.

The fitted roll-magnitude terms can bias output in the same direction on banks of either sign. At steady zero plan, roll and angle offset the correction is zero.

## Invalid data and diagnostics

The experimental filters require a seen, valid, finite `vehicleParameters` sample at most 100 ms old and valid vehicle CAN without steering override or steering faults. Invalid input discards filter history and fades the last bounded correction scalar toward zero at 0.60 / 0.65 m/s³ before speed weighting. On recovery or across a clock gap over 35 ms the filters reseed, and the remaining correction fades into the new fit through the 0.65 s ramp. These transitions intentionally differ from the offline reset, which drops the correction instantly. Inactive lateral control zeros the experimental state immediately. While the estimator source is unavailable or untrusted, the enabled controller holds the last validated native roll, offset, stiffness and ratio. Before the first valid sample it uses zero roll and offset, unit stiffness and the vehicle's nominal steering ratio.

Startup logging records the selected mode. On the centered tune, `starpilotLateralState.mazda3CenteredFeedforward` records the eight ordered left-positive features, source timestamp and validity, ramp, speed weight, blended correction before speed weighting and the applied correction. Join by `carControlMonoTime` with `carControl` for the requested torque, and use the adjacent `controlsState.lateralControlState.torqueState` for native P, I, D, F and controller saturation. The existing `starpilotCarState.ti2SteeringCommand.controlMonoTime` joins the same request to the post-limit TI2 CAN payload. `carOutput.actuatorsOutput.torque` and `torqueOutputCan` also log host-limited output. These host signals precede Panda and TI2 hardware execution.

## Validation

Frozen study digest `79f21703841f1f016f3f255b47090371f95d3686f79f51650cb27634e84a937e`. Held-out feedforward-to-TI RMSE fell from 0.1651 to 0.1036 on the archived drives. The PID residual estimate fell from 0.337 to 0.209 m/s². Both metrics used data from the original steering controller.

The four desktop cases can be replayed with `./dev python -m openpilot.starpilot.lateral.tests.mazda3_feedforward_ab --tune both /path/to/bench/*.npz`. At 423.518 s on drive 87 the proposed request changes from −0.109 to +0.199. At 533.070 s on drive 88 it changes from +0.061 to −0.080. Both are pre-actuator-limit requests. The replay holds the logged tracking errors and safety-limit inputs fixed. It reproduces these sign changes without measuring the candidate vehicle response.

The locked synthetic screen recorded 12 additional crossings of the original 0.10 rad/s yaw threshold and 619 → 626 flagged runs among 960 paired trials. The dry, noiseless surrogate uses zero steering offset and an unverified EPS model. Closed-loop tracking and stability remain unverified. Keep the setting off for public-road use pending closed-course validation.
