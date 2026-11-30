import os
root = "Dataset"
for mod in sorted(os.listdir(root)):
    for split in ("Train", "Validation", "Test"):
        d = os.path.join(root, mod, split)
        if not os.path.isdir(d): continue
        for dp, _, fs in os.walk(d):
            if fs: print(mod, split, os.path.relpath(dp, d), len(fs), sorted(fs)[:2])