"""ComARC C03 warm bench run on Pi 3. No GPIO, power switching, recording or inference."""
import csv, hashlib, os, sys, time, subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from rtlsdr import RtlSdr

base = Path.home() / 'cascade-uav/hardware_handoff/e2_e3_e5_e6_hw_control'
schedule = base / 'e6_schedule_paper_180win.csv'
digest = hashlib.sha256(schedule.read_bytes()).hexdigest()
if digest != '3469aab61f001c6fb8599b7e3515cbfa1fd12f088d5a727d9a55f79df4b410ed':
    sys.exit('STOP: schedule checksum changed')
with schedule.open() as f:
    rows = list(csv.DictReader(f))
if Counter(r['event_type'] for r in rows) != Counter(SLEEP=118, RF_ONLY=8, RF_THEN_CAM=54):
    sys.exit('STOP: unexpected events')
if any(float(r['timestamp_s']) != i*10 for i,r in enumerate(rows)):
    sys.exit('STOP: expected 10 s windows')
clock = time.monotonic
def wait_until(target):
    time.sleep(max(0, target-clock()))
def stamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')
def mark(text):
    print(stamp(), text, flush=True)
def health():
    for key in ['get_throttled','measure_temp']:
        print(subprocess.check_output(['vcgencmd',key],text=True).strip(),flush=True)
def devices():
    return tuple((Path('/sys/bus/usb/devices')/p/'devnum').read_text().strip()
                 for p in ['1-1.2','1-1.5','1-1.5.2','1-1.5.4'])
def rf():
    s = RtlSdr()
    try:
        s.sample_rate = 2.4e6
        s.center_freq = 1500e6
        s.gain = 'auto'
        x = s.read_samples(65536)
        if len(x)!=65536 or not np.isfinite(x).all():
            raise RuntimeError('invalid receiver buffer')
    finally:
        s.close()
def cam():
    c = cv2.VideoCapture('/dev/video0',cv2.CAP_V4L2)
    try:
        if not c.isOpened():
            raise RuntimeError('camera unavailable')
        for _ in range(4):
            ok,frame = c.read()
            if not ok or frame is None or not frame.size:
                raise RuntimeError('camera read failed')
    finally:
        c.release()

def run():
    initial = devices()
    mark('WARM Pi3 bench v1 | '+digest)
    print('USB IDs',initial,'OpenCV',cv2.__version__,flush=True)
    health()
    with open('events.csv','x',newline='') as f:
        out = csv.writer(f)
        out.writerow(['index','type','scheduled_s','start_s','end_s','rf_ms','cam_ms','hold_s','status'])
        print('Start in 20 seconds. Prepare the meters.',flush=True)
        time.sleep(20)
        t0=clock()
        mark('START - READ METERS NOW')
        worst = 0.0
        overruns = 0
        for i,r in enumerate(rows):
            event = r['event_type']
            wait_until(t0+10*i)
            start = clock()-t0
            rt=ct=0
            hold=float(r['hold_s']) if event!='SLEEP' else 0
            try:
                if devices()!=initial:
                    raise RuntimeError('USB numbering changed')
                if event!='SLEEP':
                    a=clock()
                    rf()
                    rt=(clock()-a)*1000
                    if event=='RF_THEN_CAM':
                        a=clock()
                        cam()
                        ct=(clock()-a)*1000
                    time.sleep(0.010+hold)
                if devices()!=initial:
                    raise RuntimeError('USB numbering changed')
            except Exception as exc:
                out.writerow([i,event,10*i,start,clock()-t0,rt,ct,hold,str(exc)])
                raise
            end=clock()-t0
            worst=max(worst,start-10*i)
            overruns+=int(end>10*(i+1))
            out.writerow([i,event,10*i,start,end,rt,ct,hold,'ok'])
            f.flush()
            if (i+1)%30==0:
                mark(f'{i+1}/180 events processed')
        wait_until(t0+1800)
        elapsed=clock()-t0
        mark(f'END - READ METERS NOW | {elapsed:.3f} seconds')
        os.fsync(f.fileno())
        print(f"Maximum start delay {worst:.3f} s | windows over deadline {overruns}",flush=True)
    health()
    if devices()!=initial:
        raise RuntimeError('USB numbering changed at end')
    mark('FINISHED: 180 rows, 62 receiver buffers, 54 camera events. Review timing.')
if __name__=='__main__':
    try:
        run()
    except Exception as exc:
        mark('INCOMPLETE: '+str(exc))
        raise
