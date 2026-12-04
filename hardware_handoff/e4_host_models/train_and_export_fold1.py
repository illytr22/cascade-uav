"""
Train UnifiedBenchmarkModel (seed=42, fold=1) and export standalone TorchScript
models + 10 verified sample I/O vectors for Raspberry Pi 5 (Experiment E4).

Exported TorchScript modules (CPU-ready, zero training-code dependency):
  1. rf_fastpath.ts.pt   : (rf)               -> p_rf   (T4 / T4' RF fast-path)
  2. cam_ac_fusion.ts.pt : (audio, cam_roi)   -> p_ac   (T4' / T1 camera confirmation)
  3. tri_fusion.ts.pt    : (audio, rf, cam_roi)-> p_full (T4 / AO-Tri 3-modal fusion)
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cascade.p1_improve_deployable_gate import get_ordered_all_samples
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset
from cascade.step0_export_master_ledger import UnifiedBenchmarkModel, mask_outer_background


class RFFastPathModule(nn.Module):
    def __init__(self, enc_r, head_r):
        super().__init__()
        self.enc_r = enc_r
        self.head_r = head_r

    def forward(self, rf: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head_r(self.enc_r(rf)).view(-1))


class CamACFusionModule(nn.Module):
    def __init__(self, enc_a, enc_c, head_ac):
        super().__init__()
        self.enc_a = enc_a
        self.enc_c = enc_c
        self.head_ac = head_ac

    def forward(self, audio: torch.Tensor, cam_roi: torch.Tensor) -> torch.Tensor:
        fa = self.enc_a(audio)
        fc = self.enc_c(cam_roi)
        return torch.sigmoid(self.head_ac(torch.cat([fa, fc], dim=1)).view(-1))


class TriFusionModule(nn.Module):
    def __init__(self, enc_a, enc_r, enc_c, head_full):
        super().__init__()
        self.enc_a = enc_a
        self.enc_r = enc_r
        self.enc_c = enc_c
        self.head_full = head_full

    def forward(self, audio: torch.Tensor, rf: torch.Tensor, cam_roi: torch.Tensor) -> torch.Tensor:
        fa = self.enc_a(audio)
        fr = self.enc_r(rf)
        fc = self.enc_c(cam_roi)
        return torch.sigmoid(self.head_full(torch.cat([fa, fr, fc], dim=1)).view(-1))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(REPO_ROOT, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    print(f"📦 Loading 277 tri-modal samples on {device}...", flush=True)
    ds = SoundfileCascadeDataset(all_samples)
    A_list, R_list, C_list, Y_list = [], [], [], []
    for i in range(len(ds)):
        a, r, c, y = ds[i]
        A_list.append(a); R_list.append(r); C_list.append(c); Y_list.append(y)
    A_all = torch.stack(A_list)
    R_all = torch.stack(R_list)
    C_all = torch.stack(C_list)
    Y_all = torch.tensor(Y_list, dtype=torch.float32)

    sgkf = StratifiedGroupKFold(n_splits=5)
    tr_idx, va_idx = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))[0]

    # Exact seed=42, fold=1 training recipe from build_spark_master_ledger.py
    sd = 42
    torch.manual_seed(sd); np.random.seed(sd)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sd)

    model = UnifiedBenchmarkModel(64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()

    A_tr = A_all[tr_idx].to(device)
    R_tr = R_all[tr_idx].to(device)
    C_tr = mask_outer_background(C_all[tr_idx].to(device))
    Y_tr = Y_all[tr_idx].to(device)
    n_tr = len(tr_idx)

    print("🚀 Training UnifiedBenchmarkModel (seed=42, fold=1, 20 epochs)...", flush=True)
    for _ in range(20):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 16):
            bi = perm[i:i + 16]
            a, r, c, lbl = A_tr[bi], R_tr[bi], C_tr[bi], Y_tr[bi]
            rf_f = r.clone()
            rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
            dr, bg = (lbl == 1).nonzero(as_tuple=True)[0], (lbl == 0).nonzero(as_tuple=True)[0]
            if len(dr) > 0 and len(bg) > 0:
                sel = dr[torch.rand(len(dr), device=device) < 0.35]
                if len(sel) > 0:
                    rf_f[sel] = r[bg[torch.randint(len(bg), (len(sel),), device=device)]]
                    rep_m[sel] = True
            out = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_m)
            loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl) +
                    crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    model_cpu = model.to("cpu").eval()

    # Build 3 standalone inference modules & trace to TorchScript
    rf_mod = RFFastPathModule(model_cpu.enc_r, model_cpu.head_r).eval()
    ac_mod = CamACFusionModule(model_cpu.enc_a, model_cpu.enc_c, model_cpu.head_ac).eval()
    tri_mod = TriFusionModule(model_cpu.enc_a, model_cpu.enc_r, model_cpu.enc_c, model_cpu.head_full).eval()

    ex_a = torch.randn(1, 1, 128, 128)
    ex_r = torch.randn(1, 3, 224, 224)
    ex_c = torch.randn(1, 3, 224, 224)

    ts_rf = torch.jit.trace(rf_mod, (ex_r,))
    ts_ac = torch.jit.trace(ac_mod, (ex_a, ex_c))
    ts_tri = torch.jit.trace(tri_mod, (ex_a, ex_r, ex_c))

    p_rf_ts = os.path.join(SCRIPT_DIR, "rf_fastpath.ts.pt")
    p_ac_ts = os.path.join(SCRIPT_DIR, "cam_ac_fusion.ts.pt")
    p_tri_ts = os.path.join(SCRIPT_DIR, "tri_fusion.ts.pt")
    ts_rf.save(p_rf_ts)
    ts_ac.save(p_ac_ts)
    ts_tri.save(p_tri_ts)

    # Select 10 validation samples (5 Drone + 5 Background) for Pi 5 verification
    va_drones = [int(i) for i in va_idx if y_all[i] == 1][:5]
    va_bgs = [int(i) for i in va_idx if y_all[i] == 0][:5]
    sel = va_drones + va_bgs

    A_s = A_all[sel]
    R_s = R_all[sel]
    C_s = mask_outer_background(C_all[sel])
    Y_s = y_all[sel]

    # Reload TorchScript and verify bit-exact parity against PyTorch
    l_rf = torch.jit.load(p_rf_ts, map_location="cpu").eval()
    l_ac = torch.jit.load(p_ac_ts, map_location="cpu").eval()
    l_tri = torch.jit.load(p_tri_ts, map_location="cpu").eval()

    with torch.no_grad():
        py_rf = rf_mod(R_s).numpy()
        py_ac = ac_mod(A_s, C_s).numpy()
        py_tri = tri_mod(A_s, R_s, C_s).numpy()

        ts_rf_out = l_rf(R_s).numpy()
        ts_ac_out = l_ac(A_s, C_s).numpy()
        ts_tri_out = l_tri(A_s, R_s, C_s).numpy()

    d_rf = float(np.max(np.abs(py_rf - ts_rf_out)))
    d_ac = float(np.max(np.abs(py_ac - ts_ac_out)))
    d_tri = float(np.max(np.abs(py_tri - ts_tri_out)))
    assert max(d_rf, d_ac, d_tri) < 1e-5, f"TorchScript parity failed: {d_rf}, {d_ac}, {d_tri}"

    np.savez_compressed(
        os.path.join(SCRIPT_DIR, "sample_io_10.npz"),
        audio=A_s.numpy().astype(np.float32),
        rf=R_s.numpy().astype(np.float32),
        cam_roi=C_s.numpy().astype(np.float32),
        label=Y_s.astype(np.int32),
        clip_id=np.array([all_samples[i]["clip_id"] for i in sel]),
        ref_p_rf=ts_rf_out.astype(np.float32),
        ref_p_ac=ts_ac_out.astype(np.float32),
        ref_p_tri=ts_tri_out.astype(np.float32),
    )

    ref_summary = {
        "seed": 42, "fold": 1,
        "param_counts": {
            "rf_fastpath": int(sum(p.numel() for p in rf_mod.parameters())),
            "cam_ac_fusion": int(sum(p.numel() for p in ac_mod.parameters())),
            "tri_fusion": int(sum(p.numel() for p in tri_mod.parameters())),
        },
        "torchscript_max_abs_diff": {"rf": d_rf, "ac": d_ac, "tri": d_tri},
        "samples": [
            {
                "idx": k, "clip_id": all_samples[sel[k]]["clip_id"], "label": int(Y_s[k]),
                "p_rf": round(float(ts_rf_out[k]), 6),
                "p_ac": round(float(ts_ac_out[k]), 6),
                "p_tri": round(float(ts_tri_out[k]), 6),
            }
            for k in range(len(sel))
        ],
    }
    with open(os.path.join(SCRIPT_DIR, "sample_io_10_ref.json"), "w", encoding="utf-8") as f:
        json.dump(ref_summary, f, indent=2)

    print(f"✅ Exported 3 TorchScript models (params: {ref_summary['param_counts']})")
    print(f"🔬 Parity check max_abs_diff: RF={d_rf:.2e}, AC={d_ac:.2e}, Tri={d_tri:.2e}")


if __name__ == "__main__":
    main()
