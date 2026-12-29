"""Model checks of Section VIII: uncertainty, wall-to-USB fit, camera cycle, timing model, start-up and break-even.
Reads only the CSV files in ../data. Needs numpy, pandas and scipy. Random numbers use fixed seeds."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
D = Path(__file__).resolve().parent.parent / 'data'
p = pd.read_csv(D / 'device_power_readings.csv'); p['W'] = p.volt_V_DC * p.current_A_DC
host = pd.read_csv(D / 'host_idle_power.csv').wall_W_AC
w = pd.read_csv(D / 'replay_windows.csv'); cnt = pd.read_csv(D / 'replay_counters.csv').set_index('run')
sel = lambda dev, date, ph: p[(p.device == dev) & (p.date == date) & (p.phase == ph)]
RUNS = list(w.run.unique()); T, HOLD = 10.0, 9.0

print('== Eq. (4): expanded uncertainty of the device powers (W, k = 2)')
def u_power(V, I, n=1, s=0.0, meter='UT658'):
    aV, aI = (0.01 * V, 0.01 * I + 0.03) if meter == 'UT658' else (0.005 * V + 0.003, 0.010 * I + 0.0003)   # error limits of the meters
    return np.sqrt((I * aV) ** 2 / 3 + (V * aI) ** 2 / 3 + s ** 2 / n)
for (dev, date, ph), g in p[~p.device.str.startswith('all')].groupby(['device', 'date', 'phase'], sort=False):
    if dev == 'microphone_sound_card' and date == '2026-12-14': continue
    n = len(g); s = g.W.std(ddof=1) if n > 1 else 0.0
    print(f"{dev:22s} {date} {ph:7s} n {n}  P {g.W.mean():.3f}  U {2 * u_power(g.volt_V_DC.mean(), g.current_A_DC.mean(), n, s, 'UT658' if dev != 'microphone_sound_card' else 'UT60EU'):.3f}")

print('== Fig. 11(a): wall power against USB power')
mic = {ph: sel('microphone_sound_card', '2026-12-18', ph).W.mean() for ph in ('before', 'active', 'after')}
x = [0.0] * len(host); y = list(host); k = ['host'] * len(host)
for dev in ('webcam', 'receiver', 'microphone_sound_card'):
    for _, r in p[(p.device == dev) & (p.date == '2026-12-14')].iterrows():
        x.append(mic[r.phase] if dev.startswith('mic') else r.W); y.append(r.wall_W_AC); k.append(dev)
for _, g in p[p.device.str.startswith('all')].groupby('nominal_time_s'): x.append(g.W.sum()); y.append(g.wall_W_AC.iloc[0]); k.append('all')
f = pd.DataFrame(dict(usb=x, wall=y, kind=k))
for name, d in (('all readings', f), ('without host-alone readings', f[f.kind != 'host'])):
    r = stats.linregress(d.usb, d.wall); t = stats.t.ppf(.975, len(d) - 2)
    print(f'{name}: n {len(d)}  slope {r.slope:.3f} +- {t * r.stderr:.3f}  intercept {r.intercept:.3f} +- {t * r.intercept_stderr:.3f} W  R2 {r.rvalue ** 2:.3f}  1/slope {1 / r.slope:.2f}')
print(f'host alone {host.mean():.3f} +- {stats.t.ppf(.975, len(host) - 1) * host.std(ddof=1) / len(host) ** .5:.3f} W')

print('== Decisions: exact 95 % interval for 100 of 100')
print(stats.binomtest(100, 100).proportion_ci())

print('== Table XXIII: read times (s)')
q = []
for run, g in w.groupby('run', sort=False):
    rel = np.nan
    for _, r in g.iterrows():
        if r.cam_ms == r.cam_ms:
            t0 = r.start_s + (r.rf_ms / 1e3 if r.event_type == 'RF_THEN_CAM' else 0.0)
            q.append((run, r.window, t0 - rel, r.cam_ms / 1e3)); rel = t0 + r.cam_ms / 1e3
q = pd.DataFrame(q, columns=['run', 'window', 'pause', 'read'])
rng = np.random.default_rng(0)
for name, v in (('receiver', w.rf_ms.dropna().values / 1e3), ('webcam', q['read'].values)):
    b = np.median(rng.choice(v, (10000, len(v))), axis=1); reg = v[v < 6]
    print(f'{name}: n {len(v)}  median {np.median(v):.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]  IQR {np.percentile(v, 25):.3f}-{np.percentile(v, 75):.3f}  regular {reg.min():.3f}-{reg.max():.3f}  above 6 s {(v > 6).sum()}')
print('share above 6 s, Wilson 95 %', stats.binomtest(9, 294).proportion_ci(method='wilson'))

print('== Eq. (9): camera cycle, read = c + k P - pause')
def fit(d):
    v = d.pause.values + d['read'].values; best = (9, 0, 0)
    for P in np.arange(.99, 1.02, 1e-4):
        cs = np.arange(0, 1, .005); e = (v[:, None] - cs) / P; m = (np.abs(e - np.round(e)) * P).mean(0); j = m.argmin()
        if m[j] < best[0]: best = (m[j], cs[j], P)
    c, P = best[1:]
    for _ in range(20):
        n = np.round((v - c) / P); e = v - c - n * P; ok = np.abs(e) < .1; P, c = np.polyfit(n[ok], v[ok], 1)
    n = np.round((v - c) / P); e = v - c - n * P
    return c, P, np.percentile(d['read'][np.abs(e) < .1], 1), e
Q = q[(q['read'] < 6) & q.pause.notna()].copy(); c, P, t0, e = fit(Q); Q['residual'] = e
predict = lambda tau, c, P, t0: c + P * np.ceil((tau + t0 - c) / P) - tau
d = (Q['read'] - predict(Q.pause, c, P, t0)).abs()
print(f'n {len(Q)}  c {c:.3f} s  P {P:.4f} s  t0 {t0:.3f} s (first percentile, shortest read {Q["read"].min():.3f} s)')
print(f'  predicted from the pause alone: within 0.1 s {(d < .1).sum()}, median error {d.median() * 1e3:.0f} ms')
print(f'  distance to the nearest fitted cycle (uses the read time itself): within 0.1 s {(np.abs(e) < .1).sum()}')
for run in RUNS:
    a, b = Q[Q.run != run], Q[Q.run == run]; c1, P1, t1, _ = fit(a); d = b['read'] - predict(b.pause, c1, P1, t1)
    print(f'  {run} predicted from the other runs: within 0.1 s {(d.abs() < .1).sum()} of {len(d)}, median deviation {d.abs().median() * 1e3:.0f} ms')
boot = np.array([fit(Q.sample(len(Q), replace=True, random_state=i))[:2] for i in range(200)]); print('  95 % interval c', np.percentile(boot[:, 0], [2.5, 97.5]).round(3), ' P', np.percentile(boot[:, 1], [2.5, 97.5]).round(4))
rng = np.random.default_rng(1); sh = []
for _ in range(200): d = Q[['pause']].copy(); d['read'] = rng.permutation(Q['read'].values); sh.append((np.abs(fit(d)[3]) < .1).mean())
print(f'  read times shuffled 200 times: within 0.1 s of the nearest fitted cycle {np.mean(sh) * 100:.0f} % on average, {np.max(sh) * 100:.0f} % at most')
print(f'  request at a random point of the cycle, regular reads: {t0 + P / 2:.2f} s on average, {t0 + P:.2f} s at most')
for _, r in q[q['read'] > 6].iterrows(): print(f"  slow read {r.run} window {r.window}: {r['read']:.2f} s, {r['read'] - predict(r.pause, c, P, t0):.2f} s above Eq. (9)")

print('== Eq. (10): start delays from the schedule, 2000 simulated runs each')
act = w[w.event_type != 'SLEEP']; reads = act[['cam_ms', 'rf_ms']].fillna(0).sum(axis=1) / 1e3
over = (act.end_s - act.start_s - reads - HOLD).groupby(act.event_type).median(); sl = w[w.event_type == 'SLEEP']; idle = (sl.end_s - sl.start_s).median()
rf = w.rf_ms.dropna().values / 1e3; res = e[np.abs(e) < .1]; ORDER = {'CAM_ONLY': 'c', 'RF_ONLY': 'r', 'RF_THEN_CAM': 'rc', 'CAM_THEN_RF': 'cr'}
def simulate(types, n=2000, seed=42):
    r = np.random.default_rng(seed); end = np.zeros(n); rel = np.full(n, np.nan); late = np.zeros(n); D = np.zeros((n, len(types)))
    for i, ty in enumerate(types):
        st = np.maximum(i * T, end); D[:, i] = st - i * T; t = st.copy()
        if ty == 'SLEEP': end = st + idle
        else:
            for o in ORDER[ty]:
                if o == 'r': t = t + r.choice(rf, n)
                else:
                    tau = t - rel; t = t + np.where(np.isnan(tau), t0 + P * r.random(n), predict(tau, c, P, t0) + r.choice(res, n)); rel = t
            end = t + HOLD + over[ty]
        late += end > (i + 1) * T
    return late, D.max(1)
tot = 0
for run, g in w.groupby('run', sort=False):
    g = g.reset_index(drop=True); L, M = simulate(list(g.event_type)); d = (g.start_s - g.scheduled_s).values; bad = np.zeros(len(g), bool); on = False
    for i in range(len(g)):
        if d[i] < .003: on = False
        bad[i] = on; on = on or g.cam_ms[i] > 6000
    tot += np.median(L)
    print(f"{run:13s} late logged {(g.end_s > g.scheduled_s + T).sum()}  model {np.median(L):.0f} ({np.percentile(L, 2.5):.0f}-{np.percentile(L, 97.5):.0f})   largest delay logged {d.max():.2f} s, regular reads {d[~bad].max():.2f} s, model {np.median(M):.2f} ({np.percentile(M, 2.5):.2f}-{np.percentile(M, 97.5):.2f}) s   load {(g.end_s - g.start_s).sum() / (T * len(g)):.3f}  reads above 6 s {(g.cam_ms > 6000).sum()}")
total = sum(simulate(list(g.event_type), seed=100 + i)[0] for i, (_, g) in enumerate(w.groupby('run', sort=False)))   # independent runs
print(f"late windows in all five runs: simulated {total.mean():.0f} on average, 95 % range {np.percentile(total, 2.5):.0f}-{np.percentile(total, 97.5):.0f} (sum of the medians {tot:.0f}), logged {int((w.end_s > w.scheduled_s + T).sum())}")
print('median overhead of the script after reads and hold (ms)', (over * 1e3).round(1).to_dict(), ' sleep window', round(idle * 1e3, 1))
rfm = np.median(rf)
for name, ty, extra in (('T1', 'CAM_ONLY', 0.0), ('T4', 'RF_THEN_CAM', rfm)):
    S = c + P * np.ceil((HOLD + over[ty] + extra + t0 - c) / P); d = []
    for run, g in w.groupby('run', sort=False):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            if g.event_type[i] == g.event_type[i - 1] == ty and g.start_s[i] - g.scheduled_s[i] > .003 and max(g.cam_ms[i], g.cam_ms[i - 1]) < 6000: d.append(g.end_s[i] - g.start_s[i])
    print(f'{name}: unbroken series S {S:.2f} s, slip {S - T:.2f} s per window, stable up to {100 * T / S:.0f} % active windows; logged back-to-back windows {np.median(d):.2f} s (n {len(d)})')

print('== Table XXV, Eqs. (1), (5), (8): device power per topology (W)')
cam, rx = sel('webcam', '2026-12-14', 'active'), sel('receiver', '2026-12-14', 'active'); m = sel('microphone_sound_card', '2026-12-18', 'active')
Pc, Pr, Pm = cam.W.mean(), rx.W.mean(), m.W.mean(); on = Pc + Pr + Pm; rd = pd.read_csv(D / 'readiness.csv').set_index('milestone').ms_after_power_request / 1e3
tc, tr = rd['one-frame capture command finished'], rd['driver link visible']; r = np.random.default_rng(7); N = 200000
lim = lambda a, b: a + b * r.uniform(-1, 1, N)
def mc(g, meter='UT658'):
    V, I = g.volt_V_DC.mean(), g.current_A_DC.mean()
    return lim(V, .01 * V) * lim(I, .01 * I + .03) if meter == 'UT658' else lim(V, .005 * V + .003) * lim(I, .010 * I + .0003)
Mc, Mr, Mm = mc(cam), mc(rx), mc(m, 'UT60EU'); hw = lambda z: (np.percentile(z, 97.5) - np.percentile(z, 2.5)) / 2
print('P_RF / P_cam', round(Pr / Pc, 2), ' 95 % interval', np.percentile(Mr / Mc, [2.5, 97.5]).round(2))
Ic, Ir = sel('webcam', '2026-12-14', 'after').W.mean(), sel('receiver', '2026-12-14', 'after').W.mean(); Im = (mic['before'] + mic['after']) / 2
for name, run, a, b in (('T1', ['T1_run1'], 0, 62), ('T5-Conflict', ['T5_3pct_run1', 'T5_3pct_run2'], 9, 62), ('T4', ['T4_run1', 'T4_run2'], 62, 54)):
    P1 = Pm + a / 180 * Pr + b / 180 * Pc; S1 = a / 180 * Pr * tr / T + b / 180 * Pc * tc / T
    M1 = Mm + a / 180 * Mr + b / 180 * Mc; Ms = M1 + a / 180 * Mr * tr / T + b / 180 * Mc * tc / T; Mo = Mm + Mr + Mc
    x = w[w.run.isin(run)]; k = len(run) * 1800; P4 = Im + Ir + Ic + x.rf_ms.sum() / 1e3 / k * (Pr - Ir) + x.cam_ms.sum() / 1e3 / k * (Pc - Ic)
    z = cnt.loc[run]; meas = (((z.A_end_mAh - z.A_start_mAh) * (z.A_start_V + z.A_end_V) + (z.B_end_mAh - z.B_start_mAh) * (z.B_start_V + z.B_end_V)) / 1000).mean()
    print(f'{name:12s} measured {meas:.2f}  Eq. (5) {P4:.2f}  Eq. (1) {P1:.3f} +- {hw(M1):.2f}, saving {100 * (1 - P1 / on):.1f} +- {100 * hw(M1 / Mo):.2f} %   with start-up {P1 + S1:.3f} +- {hw(Ms):.2f}, saving {100 * (1 - (P1 + S1) / on):.2f} +- {100 * hw(Ms / Mo):.1f} %')
print(f'break-even idle time: webcam {tc * Pc / Ic:.1f} s, receiver {tr * Pr / Ir:.1f} s')
print('== Table XXI: standard deviation (ms)'); print(pd.read_csv(D / 'inference_times.csv').groupby('model', sort=False).latency_ms.std(ddof=1).round(2).to_string())
