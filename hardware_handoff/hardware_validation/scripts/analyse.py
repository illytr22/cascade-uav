"""Recalculates the numbers of Section VIII from the CSV files in ../data. Needs pandas and numpy."""
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent.parent / 'data'
rd = lambda n: pd.read_csv(D / n)
ref = rd('reference_values.csv').set_index('quantity').value

print('== Table XXI: inference time (ms)')
t = rd('inference_times.csv')
for m, x in t.groupby('model', sort=False).latency_ms:
    print(f"{m:18s} mean {x.mean():7.2f}  p95 {x.quantile(.95):7.2f}  ratio {x.mean() / ref[m + '_ms']:5.1f}  max diff {ref[m + '_max_abs_diff']:.2e}")
g = t[t.model.str.startswith('gate')]
print('gate decisions equal to reference:', (g.reference_decision == g.pi_decision).groupby(g.model).sum().to_dict())

print('== Table XXII: device power (W)')
p = rd('device_power_readings.csv'); p['W'] = p.volt_V_DC * p.current_A_DC
m = p.groupby(['device', 'date', 'phase'], sort=False).W.mean(); print(m.round(3).to_string())
c = p[p.device.str.startswith('all')]
usb3 = c.groupby('nominal_time_s').W.sum().mean(); print('all three, USB', round(usb3, 3), ' AC', round(c.groupby('nominal_time_s').wall_W_AC.first().mean(), 3))
h = rd('host_idle_power.csv').wall_W_AC; print('host idle, AC', round(h.mean(), 3), 'n', len(h))
wl = p[p.date == '2026-12-14'].groupby(['device', 'phase'], sort=False).wall_W_AC.mean() - h.mean(); print('wall meter, increase over the host alone (W)'); print(wl.round(2).to_string())
cam, rx, mic = m['webcam', '2026-12-14', 'active'], m['receiver', '2026-12-14', 'active'], m['microphone_sound_card', '2026-12-18', 'active']
allon = cam + rx + mic; print('sum of active powers', round(allon, 3))
print('P_RF/P_cam', round(rx / cam, 2), ' smallest dP_RF / largest dP_cam', round((rx - m['receiver', '2026-12-14', 'before']) / (m['webcam', '2026-12-18', 'active'] - m['webcam', '2026-12-18', 'before']), 1), ' threshold 1 - rc/ra', round(1 - 30.2 / 34.6, 3))

print('== Table XXIV: replays')
w = rd('replay_windows.csv'); k = rd('replay_counters.csv').set_index('run'); tot = 0; rest = 0
for r, x in w.groupby('run', sort=False):
    late = x.end_s > x.scheduled_s + 10
    acq = (x.cam_ms.fillna(0) + x.rf_ms.fillna(0)) / 1000; active = x.event_type != 'SLEEP'
    other = x.end_s - x.start_s - acq - np.where(active, 9.01, 0)          # script overhead, kept as logged
    end = 0; late2 = 0
    for s, a, on, o in zip(x.scheduled_s, acq, active, other):              # hold ends 9 s after the window start
        end = max(end, s) + (max(9.0, a) + o if on else o); late2 += end > s + 10
    A = (k.A_end_mAh - k.A_start_mAh)[r] / .5; B = (k.B_end_mAh - k.B_start_mAh)[r] / .5
    W = (A * (k.A_start_V + k.A_end_V)[r] + B * (k.B_start_V + k.B_end_V)[r]) / 2000
    print(f"{r:13s} cam {x.cam_ms.notna().sum()} rf {x.rf_ms.notna().sum()}  in time {(~late).sum()} late {late.sum()}  max delay {(x.start_s - x.scheduled_s).max():.2f} s  re-timed late {late2}  A {A:.0f} mA B {B:.0f} mA  USB {W:.2f} W  ok {(x.status == 'ok').sum()}")
    tot += late.sum(); rest += late2
print('late', tot, 'of', len(w), ' re-timed', rest)
late = w.end_s > w.scheduled_s + 10
print('late by kind', late.groupby(w.event_type).agg(['sum', 'count']).to_dict('index'))
print('median read ms: receiver', round(w.rf_ms.median()), w.rf_ms.count(), ' camera', round(w.cam_ms.median()), w.cam_ms.count(), ' camera > 6 s', (w.cam_ms > 6000).sum(), ' longest other', round(w.cam_ms[w.cam_ms < 6000].max()))
delay = w.start_s - w.scheduled_s; on = delay < 0.003
streak = max(int(x.groupby(x.eq(False).cumsum()).sum().max()) for _, x in (~on).groupby(w.run))
print('started within 3 ms', on.sum(), 'of', len(w), ' longest series of delayed starts', streak, ' last window of each run on time', bool(on.groupby(w.run).last().all()))
d = {n: t[t.model == n].latency_ms.mean() / 1000 for n in t.model.unique()}; R, Cm = w.rf_ms.median() / 1000, w.cam_ms.median() / 1000
print('path to decision, s: T1', round(d['gate_1s'] + Cm + d['audio_camera_head'], 2), ' T4 fast', round(d['gate_1s'] + R + d['rf_head'], 2), ' T4 full', round(d['gate_1s'] + R + Cm + d['tri_modal_head'], 2))

print('== Eq. (1) with bench powers and replayed wake-up rates, gate processor excluded')
for n, (rf, ca) in {'T1': (0, 62), 'T5-Conflict 3%': (9, 62), 'T4': (62, 54)}.items():
    P = mic + rf / 180 * rx + ca / 180 * cam; print(f'{n:15s} {P:.2f} W  saving {100 * (1 - P / allon):.0f}%')
