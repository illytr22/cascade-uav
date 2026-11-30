"""
audit2.py -- 数据集二次审计（只用标准库，任何 Python 都能跑）
在包含 Dataset/ 的目录运行：  python cascade\audit2.py
检查三件事：
  A. 同一个 (split, 类别, 文件夹) 下，音频 / RF / 视频的 clip 编号是否一一对应
  B. 同一个 (类别, 文件夹) 在 Train/Validation/Test 之间 clip 编号是否重叠，
     以及并集是否是连续的 0..M-1（连续且不重叠 = 同一段录音被按 clip 随机拆分的典型特征）
  C. 不同 split 里是否有字节完全相同的 wav 文件
"""
import os, re, hashlib, itertools, collections

ROOT = "Dataset"
SPLITS = ("Train", "Validation", "Test")
CLASSES = ("Drone", "Background")
FRAME_RE = re.compile(r"^(\d+)_frame_(\d+)\.(jpg|jpeg|png)$", re.I)

out_lines = []
def log(s=""):
    print(s)
    out_lines.append(s)

def audio_clips(d):
    return {int(f[:-4]) for f in os.listdir(d) if f.lower().endswith(".wav") and f[:-4].isdigit()}

def frame_clips(d):
    s = set()
    for dp, _, fs in os.walk(d):
        for f in fs:
            m = FRAME_RE.match(f)
            if m:
                s.add(int(m.group(1)))
    return s

def folders(split, cls):
    d = os.path.join(ROOT, "Audio", split, cls)
    return sorted(os.listdir(d)) if os.path.isdir(d) else []

# ---------- A. 跨模态对齐 + 总数 ----------
log("== A. 跨模态 clip 编号对齐 ==")
audio_idx = {}          # (cls, folder, split) -> set
totals = collections.Counter()
bad = 0
for split in SPLITS:
    for cls in CLASSES:
        for fol in folders(split, cls):
            a = audio_clips(os.path.join(ROOT, "Audio", split, cls, fol))
            rdir = os.path.join(ROOT, "RF_Spectrograms", split, cls, fol)
            vdir = os.path.join(ROOT, "Video", split, cls, fol)
            r = frame_clips(rdir) if os.path.isdir(rdir) else set()
            v = frame_clips(vdir) if os.path.isdir(vdir) else set()
            audio_idx[(cls, fol, split)] = a
            totals[(split, cls)] += len(a)
            if not (a == r == v):
                bad += 1
                log(f"  [不一致] {split}/{cls}/{fol}: audio={sorted(a)} rf={sorted(r)} video={sorted(v)}")
log(f"  不一致的文件夹数: {bad}")
log("  音频 clip 总数 (split, class): " + ", ".join(f"{k[0]}/{k[1]}={v}" for k, v in sorted(totals.items())))

# ---------- B. 跨 split 的编号重叠 / 连续性 ----------
log("\n== B. 同名文件夹在不同 split 间的 clip 编号 ==")
keys = sorted({(c, f) for (c, f, _) in audio_idx})
n_overlap = n_partition = n_other = 0
for cls, fol in keys:
    sets = {s: audio_idx.get((cls, fol, s), set()) for s in SPLITS}
    present = [s for s in SPLITS if sets[s]]
    overlaps = [(a, b, sorted(sets[a] & sets[b])) for a, b in itertools.combinations(SPLITS, 2) if sets[a] & sets[b]]
    union = set().union(*sets.values())
    contiguous = union == set(range(max(union) + 1)) if union else False
    tag = ""
    if overlaps:
        n_overlap += 1
        tag = "编号重叠: " + "; ".join(f"{a}&{b}={ix}" for a, b, ix in overlaps)
    elif len(present) > 1 and contiguous:
        n_partition += 1
        tag = "不重叠且并集连续 -> 疑似同一录音按 clip 拆分"
    elif len(present) > 1:
        n_other += 1
        tag = "不重叠，但并集不连续"
    else:
        tag = f"只出现在 {present}"
    log(f"  {cls}/{fol}: " + " ".join(f"{s}={sorted(sets[s])}" for s in SPLITS if sets[s]) + f"  | {tag}")
log(f"  汇总: 编号重叠 {n_overlap} 个, 疑似按 clip 拆分 {n_partition} 个, 其他多 split 文件夹 {n_other} 个")

# ---------- C. wav 内容哈希 ----------
log("\n== C. 跨 split 的重复 wav（按 MD5） ==")
h2paths = collections.defaultdict(list)
for split in SPLITS:
    for cls in CLASSES:
        for fol in folders(split, cls):
            d = os.path.join(ROOT, "Audio", split, cls, fol)
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(".wav"):
                    with open(os.path.join(d, f), "rb") as fh:
                        h2paths[hashlib.md5(fh.read()).hexdigest()].append(os.path.join(split, cls, fol, f))
dups = {h: p for h, p in h2paths.items() if len(p) > 1}
cross = {h: p for h, p in dups.items() if len({x.split(os.sep)[0] for x in p}) > 1}
log(f"  wav 总数 {sum(len(p) for p in h2paths.values())}, 内容重复组 {len(dups)}, 其中跨 split {len(cross)}")
for h, p in list(cross.items())[:20]:
    log("   " + "  <->  ".join(p))

os.makedirs("results", exist_ok=True)
with open(os.path.join("results", "data_audit2.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out_lines))
print("\n已保存到 results\\data_audit2.txt")