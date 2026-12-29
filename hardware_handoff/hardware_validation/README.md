# Hardware validation (Section VIII)

Bench data behind Section VIII of *Energy-Aware Acoustic Cascades for Tri-Modal UAV Detection*. The bench was designed, built from his own equipment, instrumented and measured by Sachin Raosaheb Dalvi ([DALVI12](https://github.com/DALVI12), ComARC project, VILNIUS TECH) in the laboratories and office of VILNIUS TECH, Vilnius, Lithuania, between 14 and 21 December 2026. The cascade, the models, the reference decisions and the wake-up schedules come from the other authors of the paper (see `hardware_handoff/`). Please cite the paper when you use these data.

## Bench

Raspberry Pi 3 Model B v1.2, RTL-SDR Blog V4 (1.5 GHz, 2.4 MS/s, 65,536 samples per read), Smartronix HD USB webcam, Natec Fox microphone with USB sound card. Meters: Esperanza ELA103 (AC, 0.1 W and 1 Wh steps), two UNI-T UT658 (USB, 0.01 A and 1 mAh steps), UT60EU multimeter. Meter A: hub with receiver and sound card. Meter B: webcam. The wall value contains both USB branches.

## Experiments

The campaign comprises **21 experiments with 38 experimental runs**; `data/experimental_runs.csv` lists them one by one. A repeated test counts as a further run of the same experiment.

| Experiments | Number | Runs | In the paper |
|---|---:|---:|---|
| Power of the Pi 3 alone | 1 | 4 | yes |
| Power of the webcam, the microphone and the receiver, one by one | 3 | 5 | yes |
| Power with all three devices acquiring | 1 | 1 | yes |
| Check of the USB meters | 1 | 1 | yes |
| Restart of the webcam and the receiver supply | 2 | 2 | yes |
| Inference time of the gate (two window lengths) and the three heads, 100 timed runs each | 5 | 5 | yes |
| 30 min schedule replays of T1, T4 and T5-Conflict | 3 | 5 | yes |
| Power under background loads: image processing, receiver, recorded audio | 5 | 15 | no |
| **Total** | **21** | **38** | **23 runs** |

Set-up checks, preliminary readings and runs that ended early are not counted. The background loads are general tasks and not models of the cascade; their readings are in `data/background_power_readings.csv`.

## Names of the replayed cascades

The acoustic gate listens continuously in all of them (Section III-C of the paper).

| Name | What a gate pass wakes |
|---|---|
| T1 | Only the camera |
| T4 | The RF receiver first; the camera only if the receiver is not confident |
| T5-Conflict (3%) | The camera first; the receiver only if audio and camera disagree. 3% is the target for receiver wake-ups on background |

## Files

| File | Content |
|---|---|
| `data/experimental_runs.csv` | All 38 experimental runs with date, use in the paper and data file |
| `data/replay_windows.csv` | 900 windows of the five complete 30 min replays, as logged on the Pi |
| `data/replay_incomplete_attempts.csv` | 109 windows of four attempts that ended early; not used in the paper's results |
| `data/replay_counters.csv` | Meter counters at the start and end of each replay |
| `data/inference_times.csv` | 500 timed runs on the Pi 3, with gate decisions |
| `data/device_power_readings.csv` | Wall power, voltage and current of each device before, during and after use |
| `data/host_idle_power.csv` | Pi 3 without devices |
| `data/background_power_readings.csv` | Wall power, and USB voltage and current for the receiver, under background loads; not used in the paper |
| `data/meter_checks.csv` | USB meters against each other and against the multimeter |
| `data/readiness.csv` | Time to readiness after the USB supply is restored, one trial per device |
| `data/reference_values.csv` | Reference times, score differences and decision margins, with their source |
| `data/test_id_map.csv` | E0–E6 of the paper against the test names used on the bench |
| `scripts/analyse.py` | Recalculates the counts, means and medians of Section VIII |
| `scripts/model_checks.py` | Uncertainty, wall-to-USB fit, camera cycle, timing model, start-up and break-even times: Eqs. (4)–(10), Figs. 11 and 12, Tables XXII–XXV |
| `scripts/replay_*.py` | Records of the replay scripts as run on the Pi, supply on (T5 and T1 import the T4 script as `t4_reference.py`) |
| `figures/` | Figs. 10–13 |

Run `python3 scripts/analyse.py` (pandas, numpy) and `python3 scripts/model_checks.py` (also scipy, about 30 s).

## Columns of the data files

All files are comma-separated text with a decimal point; the unit is part of the column name. An empty field means that the value does not apply or was not read.

| Column | Meaning |
|---|---|
| `run`, `topology`, `date` | Replay, cascade (T1, T4, T5-Conflict 3%) and day of the test |
| `window` | Number of the 10 s window in the replay, 0–179 |
| `event_type` | What the window wakes: `SLEEP` (nothing), `CAM_ONLY`, `RF_ONLY`, `RF_THEN_CAM`, `CAM_THEN_RF` |
| `scheduled_s`, `start_s`, `end_s` | Planned start, logged start and logged end, counted from the start of the replay |
| `rf_ms`, `cam_ms` | Duration of the receiver and camera read, with opening and closing the device |
| `hold_s` | Hold after the reads: 9 s in an active window, 0 s in a sleep window |
| `status` | `ok`, or the error that ended the replay |
| `model`, `run`, `latency_ms` | Model, number of the timed run (0–99) and its duration (`inference_times.csv`) |
| `reference_decision`, `pi_decision` | Gate decision on the reference platform and on the Pi 3: 1 = pass, 0 = no pass |
| `phase`, `nominal_time_s` | Before, during (`active`) or after use, and planned time of the reading in that phase |
| `wall_W_AC`, `volt_V_DC`, `current_A_DC` | Displayed wall power, USB voltage and USB current |
| `mode` | Load without a break (`continuous`) or 20 s on and 20 s off (`with pauses`); `phase` is then `active` or `pause` |
| `experiment`, `run`, `used_in_paper`, `key_in_data_file` | Number of the experiment, number of its run, use in the paper, and the name under which the data stand in the data file |
| `wall_start`, `wall_end` | Energy counter of the wall meter, in the unit of `wall_unit_as_written` |
| `A_…_mAh`, `B_…_mAh`, `A_…_V`, `B_…_V` | Charge counter and voltage of USB meters A and B at the start and end of a replay |
| `milestone`, `ms_after_power_request` | Step until a device is ready, and its time after the command to restore the USB supply |

## Notes for reuse

- Meter values were read by eye and copied from handwritten sheets. In T5 run 1 both meter A voltages were corrected by overwriting on the sheet and are read as 5.10 V. One charge reading (T4 run 1, meter B) was noted as 2.66 and is taken as 266 mAh; the reason is in the remark column. The meters have no calibration record; `data/meter_checks.csv` holds the comparisons that were made.
- A window is late when it ends more than 10 s after its scheduled start.
- The USB supply stayed on during all replays. Power during the 9 s hold was not recorded separately.
- The replays follow schedules fixed in advance; no live audio is classified. The order of the 180 windows is reproduced by `numpy.random.seed(42)` and `numpy.random.shuffle` on a list of 54 `RF_THEN_CAM`, 8 `RF_ONLY` and 118 `SLEEP` entries.
- In `replay_counters.csv` the wall unit was not always written on the sheet. All runs use the same counter, which was labelled kWh for T4; for T1 and T5-Conflict kWh is inferred.
- During the 60 s run with all three devices the receiver reported at least 176 lost bytes, and at least 164 in the receiver power test. These runs are used for power only.
- The two analysis scripts run directly on the CSV files. The replay scripts are kept as records: they expect the original file names, schedule paths, USB ports and camera, and do not run elsewhere without changes. A replay script with a cold mode (supply switched off between uses) is in `hardware_handoff/e2_e3_e5_e6_hw_control/`.
- Eq. (9) is checked in two ways: by the value it predicts from the pause alone (278 of 280 reads within 0.1 s) and by the distance to the nearest fitted cycle, which uses the read time itself (279 of 280). The paper gives the first number.
- The timing model takes its read times from the same five replays. It tests the mechanism and is not an independent forecast.
- Standard deviations are sample values (n − 1).
- The meter error limits in `scripts/model_checks.py` are published limits: UT658 ±1% (voltage) and ±(1% + 3 digits) (current below 0.5 A), UT60EU ±(0.5% + 3 digits) (voltage) and ±(1% + 3 digits) (direct current, 999.9 mA range). The 3 digits of the UT658 below 0.5 A come from the specification as distributors publish it; the UNI-T flyer gives ±(1% + 2 digits) without a remark on low currents. The wider limit is used here.
- In the wall-to-USB fit the microphone's wall readings are of 14 December and its USB power is the multimeter value of 18 December.
- The start-up energy assumes the active power during the start-up time; it was not measured.
- The re-timed windows, the simulated delays and the values from Eqs. (1) and (5) are calculations, not measurements.
