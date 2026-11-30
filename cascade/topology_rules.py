
"""
topology_rules.py -- T1~T4 的决策规则只写一份（纯 Python + numpy，不依赖 torch）。
 
相对你原来的 evaluate_tactical_topologies：
  1. 无人机分支和背景分支共用同一个函数，不会出现“改了一处忘了另一处”。
  2. 期望功耗 = (1-先验) * 背景平均功耗 + 先验 * 无人机平均功耗。
     原代码只对背景样本取平均，漏掉了无人机触发更多级传感器的开销，
     也因此看不到 T4 快速通道对无人机省下的相机功耗。
  3. 延迟只对“真正报警了的无人机”取平均；漏检的无人机没有“报警延迟”。
  4. 同时返回 FP 个数和背景样本数，方便做置信区间（不要只给折算后的 FA/Hour）。
  5. 静默场景：把 p_rf 设为 0.0，p_ac / p_full 用“特征层屏蔽 RF”的前向结果。
 
函数签名里的概率都是 [0,1] 的 sigmoid 概率，pa 是音频头概率。
"""
import numpy as np
 
PARAMS = {
    "P_audio": 50.0, "P_rf": 1500.0, "P_camera": 3500.0,   # mW（占位值，需替换为实测）
    "T_wake_rf": 50.0, "T_wake_cam": 300.0,                  # ms（占位值）
    "T_inf_a": 10.0, "T_inf_r": 20.0, "T_inf_c": 40.0,       # ms（占位值）
    "WINDOW_SEC": 1.0,
}
 
 
def run_topology(t, pa, p_rf, p_ac, p_full, th_a, P=PARAMS):
    """返回 (是否报警, 该样本消耗的功耗 mW, 该样本的耗时 ms)。"""
    power, lat = P["P_audio"], P["T_inf_a"]
    if pa < th_a:                                   # 音频门拦截：只有麦克风在工作
        return False, power, lat
 
    if t == "T1":                                   # 音频 -> 相机
        power += P["P_camera"]
        lat += P["T_wake_cam"] + P["T_inf_c"]
        return bool(p_ac >= 0.50), power, lat
 
    power += P["P_rf"]                              # T2/T3/T4 都先唤醒 RF
    lat_rf = P["T_wake_rf"] + P["T_inf_r"]
 
    if t == "T2":                                   # 严格 RF 门：RF 不确认就不开相机
        lat += lat_rf
        if p_rf < 0.50:
            return False, power, lat
        power += P["P_camera"]
        lat += P["T_wake_cam"] + P["T_inf_c"]
        return bool(p_full >= 0.50), power, lat
 
    if t == "T3":                                   # RF 作为证据：并行唤醒相机，阈值随 RF 变化
        power += P["P_camera"]
        lat += max(lat_rf, P["T_wake_cam"]) + P["T_inf_c"]
        th = 0.35 if p_rf >= 0.50 else 0.65
        return bool(p_full >= th), power, lat
 
    if t == "T4":                                   # T3 + RF 高置信直接报警（免相机）
        lat += lat_rf
        if p_rf >= 0.85:
            return True, power, lat
        power += P["P_camera"]
        lat += P["T_wake_cam"] + P["T_inf_c"]
        return bool(p_full >= 0.65), power, lat
 
    raise ValueError(t)
 
 
def evaluate_topology(t, y, pa, p_rf, p_ac, p_full, th_a, prior=0.05, P=PARAMS):
    y = np.asarray(y).astype(int)
    out = [run_topology(t, pa[i], p_rf[i], p_ac[i], p_full[i], th_a, P) for i in range(len(y))]
    alarm = np.array([o[0] for o in out])
    power = np.array([o[1] for o in out])
    lat = np.array([o[2] for o in out])
    pos, neg = (y == 1), (y == 0)
 
    fpr = alarm[neg].mean() if neg.any() else np.nan
    return {
        "recall": alarm[pos].mean() if pos.any() else np.nan,
        "fpr": fpr,
        "fp": int(alarm[neg].sum()), "n_neg": int(neg.sum()),
        "fa_per_hour": fpr * (1.0 - prior) * 3600.0 / P["WINDOW_SEC"],
        "power_bg": power[neg].mean() if neg.any() else np.nan,
        "power_drone": power[pos].mean() if pos.any() else np.nan,
        "power_expected": (1 - prior) * power[neg].mean() + prior * power[pos].mean(),
        "latency_detected": lat[pos & alarm].mean() if (pos & alarm).any() else np.nan,
    }
 
 
if __name__ == "__main__":
    # 无需数据的自检：构造一组假概率，检查各拓扑的行为是否符合预期
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.5).astype(int)
    pa = np.clip(0.5 * y + rng.normal(0.3, 0.2, n), 0, 1)
    p_rf = np.clip(0.9 * y + rng.normal(0.05, 0.05, n), 0, 1)
    p_ac = np.clip(0.8 * y + rng.normal(0.1, 0.15, n), 0, 1)
    p_full = np.clip(0.9 * y + rng.normal(0.05, 0.1, n), 0, 1)
    for t in ("T1", "T2", "T3", "T4"):
        r = evaluate_topology(t, y, pa, p_rf, p_ac, p_full, th_a=0.3)
        print(t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    # 静默：p_rf=0，T2 必然 0 召回（这是设计性质，不是实验结果）
    r = evaluate_topology("T2", y, pa, np.zeros(n), p_ac, p_full, th_a=0.3)
    assert r["recall"] == 0.0
    # T4 对无人机的功耗应不高于 T3（快速通道免相机）
    r3 = evaluate_topology("T3", y, pa, p_rf, p_ac, p_full, th_a=0.3)
    r4 = evaluate_topology("T4", y, pa, p_rf, p_ac, p_full, th_a=0.3)
    assert r4["power_drone"] <= r3["power_drone"]
    print("自检通过")
 