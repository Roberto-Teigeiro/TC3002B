import subprocess

# Profiles grouped by architecture ─────────────────────────────────────────────────────────────────
GPU_PROFILES = {
    "turing": """
GPU Architecture: Turing (Use with the models: Tesla T4, T4, RTX 2060, RTX 2070, RTX 2080, RTX 2080 Ti, Quadro RTX 4000, Quadro RTX 5000, Quadro RTX 6000, Quadro RTX 8000)
Compute Capability: 7.5
Warp Size: 32
Shared Memory per SM: 64 KB
Max Thread Blocks per SM: 16
Max Concurrent Warps per SM: 32
Tensor Cores: Yes (1st generation, FP16/INT8)

Triton Recommendations:
- Elementwise kernels: num_warps=4 or 8, tile_sizes=[64, 128]
- Reduction kernels:   num_warps=8,      tile_sizes=[128, 256]
- GEMM kernels:        num_warps=4 or 8, preferred_tiles=[[64,64],[128,128]]
- Avoid tiles larger than 128 in any dimension (shared memory constraint)
- num_stages=2 is safe; avoid 3+ due to limited shared memory
""",

    "ampere_a": """
GPU Architecture: Ampere A (Use with the models: A100, A30, A40)
Compute Capability: 8.0
Warp Size: 32
Shared Memory per SM: 164 KB
Max Thread Blocks per SM: 32
Max Concurrent Warps per SM: 64
Tensor Cores: Yes (3rd generation, FP16/BF16/TF32/FP64)

Triton Recommendations:
- Elementwise kernels: num_warps=4 or 8, tile_sizes=[128, 256]
- Reduction kernels:   num_warps=8,      tile_sizes=[256, 512]
- GEMM kernels:        num_warps=8,       preferred_tiles=[[128,128],[128,256]]
- num_stages=3 or 4 recommended (large shared memory allows deep pipelining)
- Prefer BF16 over FP16 for training workloads
""",

    "ampere_b": """
GPU Architecture: Ampere B (Use with the models: RTX 3070, RTX 3080, RTX 3090, RTX 3090 Ti, A10, A16, A2, A6000)
Compute Capability: 8.6
Warp Size: 32
Shared Memory per SM: 100 KB
Max Thread Blocks per SM: 16
Max Concurrent Warps per SM: 48
Tensor Cores: Yes (3rd generation, FP16/BF16/TF32, no FP64)

Triton Recommendations:
- Elementwise kernels: num_warps=4 or 8, tile_sizes=[128, 256]
- Reduction kernels:   num_warps=8,      tile_sizes=[128, 256]
- GEMM kernels:        num_warps=4 or 8, preferred_tiles=[[64,128],[128,128]]
- num_stages=3 recommended; avoid 4+ (less shared memory than A100)
- No FP64 tensor cores; prefer FP16/BF16/TF32
""",

    "ada_lovelace": """
GPU Architecture: Ada Lovelace (Use with the models: RTX 4070, RTX 4070 Ti, RTX 4080, RTX 4090, RTX 4000 Ada, RTX 5000 Ada, RTX 6000 Ada, L4, L40)
Compute Capability: 8.9
Warp Size: 32
Shared Memory per SM: 100 KB
Max Thread Blocks per SM: 24
Max Concurrent Warps per SM: 48
Tensor Cores: Yes (4th generation, FP8/FP16/BF16/TF32)

Triton Recommendations:
- Elementwise kernels: num_warps=4 or 8, tile_sizes=[128, 256]
- Reduction kernels:   num_warps=8,      tile_sizes=[128, 256]
- GEMM kernels:        num_warps=4 or 8, preferred_tiles=[[128,128],[128,256]]
- num_stages=3 recommended
- FP8 available for inference workloads (significant throughput gain)
- Higher clock speeds than Ampere compensate for similar shared memory size
""",

    "hopper": """
GPU Architecture: Hopper (Use with the models: H100, H800)
Compute Capability: 9.0
Warp Size: 32
Shared Memory per SM: 228 KB
Max Thread Blocks per SM: 32
Max Concurrent Warps per SM: 64
Tensor Cores: Yes (4th generation, FP8/FP16/BF16/TF32/FP64)

Triton Recommendations:
- Elementwise kernels: num_warps=8,        tile_sizes=[256, 512]
- Reduction kernels:   num_warps=8 or 16,  tile_sizes=[256, 512]
- GEMM kernels:        num_warps=8,         preferred_tiles=[[128,256],[256,128]]
- num_stages=4 or 5 recommended (largest shared memory allows deep pipelining)
- FP8 strongly preferred for inference (2x throughput vs FP16)
- Supports Tensor Memory Accelerator (TMA): use large tiles with tl.load
"""
}

# GPU detection and profile loading ─────────────────────────────────────────────────────────────────
def detect_gpu_name() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return ""

def load_gpu_profile(gpu_name: str) -> str:
    for profile in GPU_PROFILES.values():
        if gpu_name in profile:
            return profile.strip()
    return ""

# Execution ─────────────────────────────────────────────────────────────────
DETECTED_GPU    = detect_gpu_name()
ACTIVE_PROFILE  = load_gpu_profile(DETECTED_GPU)

if ACTIVE_PROFILE:
    print(f"GPU detected:      {DETECTED_GPU}")
    print(f"Profile loaded:\n{ACTIVE_PROFILE}")
else:
    print(f"GPU detected: {DETECTED_GPU}")
    print("Warning: no profile found for this GPU. Proceeding without hardware context.")