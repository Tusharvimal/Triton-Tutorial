# Triton GPU Kernels

A collection of GPU kernels written in [Triton](https://triton-lang.org/), an open-source GPU programming language that compiles to PTX and supports both NVIDIA and AMD GPUs. These are written as part of a hands-on GPU programming portfolio, following the official Triton tutorials line by line with full understanding of the underlying hardware.

**Hardware:** NVIDIA RTX 5070 (Blackwell sm_120) | CUDA 13.2 | 46 SMs | 12GB VRAM | ~336 GB/s memory bandwidth

---

## Kernels

### 1. Vector Addition (`vector_add.ipynb`)

Element-wise addition of two float32 vectors using a 1D Triton kernel.

**What it covers:**
- Basic Triton kernel structure (`@triton.jit`, `tl.program_id`, `tl.arange`)
- 1D grid launch and block-level pointer arithmetic
- Masking for non-power-of-2 input sizes
- `tl.load` and `tl.store` with mask

**Benchmark result:** Triton matches PyTorch throughput (~390 GB/s) at large sizes, confirming the kernel is memory-bandwidth bound and correctly implemented.

---

### 2. Fused Softmax (`fused_softmax.ipynb`)

Row-wise softmax over a 2D float32 matrix using a fused Triton kernel. Each block processes one full row, keeping intermediate values in registers and never writing them back to HBM.

**What it covers:**
- Block-per-row parallelism and grid-stride loop pattern
- Occupancy calculation from device properties (register and shared memory constraints)
- `tl.constexpr` for compile-time block size optimization
- Numerically stable softmax via max subtraction before exp
- Software pipelining with `num_stages` in `tl.range`
- Masking for non-power-of-2 column counts

**Benchmark result:** Triton fused softmax achieves ~250-370 GB/s, matching PyTorch's production softmax and running ~2x faster than a naive unfused PyTorch baseline (~100-180 GB/s).

| Provider | Avg Throughput |
|---|---|
| Triton (fused) | ~300 GB/s |
| PyTorch | ~300 GB/s |
| Naive Softmax | ~140 GB/s |

**Key insight:** The bottleneck is never compute — it is memory traffic. The naive baseline reads and writes intermediate results to HBM between ops. The fused kernel eliminates those round-trips entirely.

---

## Setup

```bash
pip install torch triton --index-url https://download.pytorch.org/whl/cu121
```

Tested on:
- Python 3.11
- PyTorch nightly
- Triton latest
- CUDA 13.2
- WSL2 Ubuntu on RTX 5070

---

## What's Next

- Fused Linear + SiLU kernel in Triton (Project 2)
- End-to-end inference optimization on a small transformer (Project 3)
- GPU-accelerated genomics variant calling kernel (Project 4)
