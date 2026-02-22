# zcuda-demo

A downstream demo project integrating [zCUDA](https://github.com/coderonion/zcuda) as a
**Zig package dependency** (via git URL or local path), simulating the full downstream user experience.

Covers five progressively complex integration scenarios — from zero-copy CUDA C++ JIT
compilation to cross-validated Zig kernel vs cuBLAS performance benchmarking.

---

## What This Demonstrates

| # | Section | Key API / Technique |
|---|---------|---------------------|
| 1 | **NVRTC JIT** — CUDA Binding Layer | `nvrtc.compilePtx` → `ctx.loadModule` → `stream.launch` |
| 2 | **Kernel DSL** — Pure Zig GPU Kernels | `export fn` + `@import("demo_kernels")` bridge module |
| 3 | **cuBLAS Binding** — SGEMM | `CublasContext.init(ctx)` → `blas.sgemm(...)` |
| 4 | **Cross-validation** | Zig `tiledMatmul` (TILE=16 shared-mem) vs cuBLAS SGEMM, element-wise diff + relative error |
| 5 | **Performance Benchmark** | `CudaEvent.elapsedTime`, warm-up pass, GFLOP/s, Zig/cuBLAS ratio |

### Zig GPU Kernels (`src/kernel/demo_kernels.zig`)

| Kernel | Operation | Used in |
|--------|-----------|---------|
| `vectorAdd` | `C[i] = A[i] + B[i]` | Section 2, Benchmark A |
| `saxpy` | `y[i] = a·x[i] + y[i]` | Section 2 |
| `tiledMatmul` | `C = A × B` (TILE=16, shared memory) | Section 4, Benchmark B |

---

## Requirements

- Zig `0.16.0-dev.2535+b5bd49460`
- CUDA Toolkit 12.x (`libcuda`, `libcudart`, `libnvrtc`, `libcublas`)
- NVIDIA GPU (Compute Capability 7.0+)
- `zcuda` v0.2.0 — declared in `build.zig.zon` (git URL or local path)

## Build & Run

```bash
# Compile Zig kernels → PTX (only needed once, or when kernels change)
zig build compile-kernels -Dgpu-arch=sm_86

# Build and run all 5 sections
zig build run -Dgpu-arch=sm_86
```

Replace `sm_86` with your GPU's SM version (e.g. `sm_80` for A100, `sm_89` for RTX 4090).

### How the build.zig works

The demo's [`build.zig`](build.zig) uses helpers exported from zcuda — **no boilerplate needed**:

```zig
const bridge = @import("zcuda").build_helpers;

const gpu_arch  = b.option([]const u8, "gpu-arch", "Target SM arch") orelse "sm_80";
const embed_ptx = b.option(bool,       "embed-ptx", "Embed PTX in binary") orelse false;

// 1. Resolve nvptx64 target
const nvptx_target = bridge.resolveNvptxTarget(b, gpu_arch);

// 2. Create GPU-side device intrinsics module (hides internal paths & sm_version wiring)
const device_mod = bridge.makeDeviceModule(b, zcuda_dep, nvptx_target, gpu_arch);

// 3. Discover kernels + generate type-safe bridge modules
const kernels      = bridge.discoverKernels(b, "src/kernel/");
const bridge_result = bridge.addBridgeModules(b, kernels, .{
    .embed_ptx    = embed_ptx,
    .device_mod   = device_mod,
    .nvptx_target = nvptx_target,
    // ...
});
```

All the GPU arch parsing (`parseSmVersion`, `smVersionToCpuModel`, `resolveTargetQuery`) and
device module wiring (`device_options`, internal `src/kernel/device.zig` path) are handled
inside `build_helpers` — downstream users never need to copy that boilerplate.

---

## Verified Output (RTX 3080 Ti, sm_86, CUDA 12.8)

```
╔══════════════════════════════════════════════════════╗
║           zcuda-demo: Downstream User Demo           ║
╚══════════════════════════════════════════════════════╝

Device     : NVIDIA GeForce RTX 3080 Ti
Capability : 8.6

─── Section 1: CUDA Binding Layer (NVRTC JIT) ───
[PASS] NVRTC JIT: C++ add1 kernel (1024 elems, 1.0 → 2.0)

─── Section 2: Kernel DSL (pure Zig kernels, bridge module) ───
[PASS] Zig kernel vectorAdd  (n=8192, C[i]=A[i]+B[i])
[PASS] Zig kernel saxpy      (n=8192, y=2.5*x+y)

─── Section 3: cuBLAS Binding (SGEMM 256×256) ───
[PASS] cuBLAS SGEMM (256×256×256, non-zero result)

─── Section 4: Cross-validation (Zig tiledMatmul vs cuBLAS SGEMM) ───
  Matrix size   : 256×256×256
  Max elem diff : 0.000000
  Relative error: 0.000e0
[PASS] Zig tiledMatmul == cuBLAS SGEMM  (max_diff=0.000000 < 0.01)

─── Section 5: Performance Benchmark (Zig Kernel vs cuBLAS) ───
  Benchmark A — vectorAdd / saxpy  (N = 1048576)
    Zig kernel vectorAdd :    0.022 ms  →    48.76 GElem/s
    cuBLAS saxpy         :    0.020 ms  →    51.20 GElem/s
    Ratio (Zig/cuBLAS)   : 1.05x

  Benchmark B — tiledMatmul / sgemm  (512×512)
    Zig kernel tiledMatmul :    0.111 ms  →  2427.26 GFLOP/s
    cuBLAS sgemm           :    0.036 ms  →  7489.83 GFLOP/s
    Ratio (Zig/cuBLAS)     : 3.09x

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✓  All correctness checks PASSED  (Sections 1–4)
```

---

## Implementation Notes

### Section 4 — cuBLAS Row-major Trick

cuBLAS uses **column-major** storage; Zig/C arrays are **row-major**. A naïve
call produces the **transpose** of the intended result (not a small FP error —
the entire matrix is wrong). The fix is a zero-cost mathematical reframing:

```
C = A × B  (row-major)  ⟺  Cᵀ = Bᵀ × Aᵀ  (column-major)
```

Since cuBLAS reads row-major data as its own transpose, **swap A ↔ B** in the
call arguments to compute the correct row-major result:

```zig
// ❌ WRONG — cuBLAS computes Cᵀ when given row-major data:
try blas.sgemm(.no_transpose, .no_transpose, n, n, n,
    1.0, d_A, n, d_B, n, 0.0, d_C, n);

// ✅ CORRECT — swap A↔B, zero runtime overhead:
try blas.sgemm(.no_transpose, .no_transpose, n, n, n,
    1.0, d_B, n, d_A, n, 0.0, d_C, n);
```

Result: `max_diff = 0.000000`, `rel_err = 0` (exact match for integer-valued
test matrices). → Full explanation: [`zcuda/docs/cublas/README.md`](../zcuda/docs/cublas/README.md)

### Section 5 — Benchmark Methodology

Mirrors `zcuda/examples/…/perf_benchmark.zig`:

- **Warm-up pass** — one un-timed launch to eliminate driver init and JIT overhead
- **Timed pass** — `CudaEvent.record` → kernel → `CudaEvent.record` → `ev_stop.synchronize()` → `elapsedTime()`
- **GFLOP/s** (GEMM) = `2 × M × N × K ÷ time_s ÷ 1e9`
- **GElem/s** (vectorAdd) = `N ÷ time_s ÷ 1e9`

The 3.09× gap between Zig `tiledMatmul` and cuBLAS SGEMM is expected: cuBLAS
uses hand-tuned PTX/assembly with double-buffered shared memory and warp-level
MMA primitives, while the Zig kernel is a straightforward TILE=16 reference
implementation.

---

## Project Structure

```
zcuda-demo/
├── build.zig.zon              # package manifest: zcuda v0.2.0 (git URL or local path)
├── build.zig                  # discovers kernels, generates bridge, links CUDA libs
├── src/
│   ├── kernel/
│   │   └── demo_kernels.zig   # GPU kernels: vectorAdd, saxpy, tiledMatmul (TILE=16)
│   └── main.zig               # host application — 5 demo sections
└── README.md
```
