import torch
from thop import profile
from thop import clever_format

# Import your constructed model
from cascade.train import ConditionalCascadeWakeUpModel

def measure_efficiency():
    print("="*60)
    print("🔍 Algorithmic Complexity and Parameter Analysis (Algorithmic Efficiency)")
    print("="*60)
    
    device = torch.device("cpu") # CPU is sufficient for FLOPs calculation
    model = ConditionalCascadeWakeUpModel(feature_dim=64).to(device)
    model.eval()

    # Construct dummy inputs for a single sample (Batch Size = 1)
    dummy_audio = torch.randn(1, 1, 128, 128)
    dummy_rf = torch.randn(1, 3, 224, 224)
    dummy_video = torch.randn(1, 3, 224, 224)

    # ---------------------------------------------------------
    # 1. Calculate parameters and FLOPs for each independent module
    # ---------------------------------------------------------
    # T0: Audio encoder only + audio classification head
    flops_audio, params_audio = profile(model.audio_encoder, inputs=(dummy_audio,), verbose=False)
    # T1: RF encoder
    flops_rf, params_rf = profile(model.rf_encoder, inputs=(dummy_rf,), verbose=False)
    # T2: Video encoder
    flops_video, params_video = profile(model.video_encoder, inputs=(dummy_video,), verbose=False)
    
    # FLOPs for fusion heads (Fully connected layer computation is minimal, rough addition here)
    flops_head_a = 64 * 1
    flops_head_ar = 128 * 1
    flops_head_full = 192 * 1
    
    flops_T0 = flops_audio + flops_head_a
    flops_T1 = flops_T0 + flops_rf + flops_head_ar
    flops_T2 = flops_T1 + flops_video + flops_head_full
    
    total_params = sum(p.numel() for p in model.parameters())

    print("\n[Static Metrics] Hardware Resource Requirements:")
    print(f"- Total Parameters: {total_params / 1e6:.4f} M")
    print(f"- T0 Stage (Audio Only) Peak Computation: {flops_T0 / 1e6:.2f} MFLOPs")
    print(f"- T1 Stage (Audio+RF) Peak Computation: {flops_T1 / 1e6:.2f} MFLOPs")
    print(f"- T2 Stage (All Modalities) Peak Computation: {flops_T2 / 1e6:.2f} MFLOPs")
    
    # ---------------------------------------------------------
    # 2. Calculate [Dynamic Expected FLOPs] (Based on optimal simulation result 0.10/0.90)
    # ---------------------------------------------------------
    # Using data from the previous simulation run (Threshold 0.10/0.90)
    p_T0 = 0.116  # T0 exit ratio 11.6%
    p_T2 = 0.215  # T2 (all open) ratio 21.5%
    p_T1 = 1.0 - p_T0 - p_T2 # T1 exit ratio approx 66.9%
    
    expected_flops = (p_T0 * flops_T0) + (p_T1 * flops_T1) + (p_T2 * flops_T2)
    
    print("\n[Dynamic Metrics] Actual expected computation based on 0.10/0.90 threshold:")
    print(f"- P(T0 exit) = {p_T0:.1%}")
    print(f"- P(T1 exit) = {p_T1:.1%}")
    print(f"- P(T2 exit) = {p_T2:.1%}")
    print("-" * 40)
    print(f"🌟 Expected FLOPs: {expected_flops / 1e6:.2f} MFLOPs")
    print(f"🌟 FLOPs Reduction: {(1 - expected_flops/flops_T2):.2%} (Compared to always-on model)")
    print("="*60)

if __name__ == "__main__":
    measure_efficiency()