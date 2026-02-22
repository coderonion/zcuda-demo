// demo_kernels.zig — Pure Zig GPU kernels for zcuda-demo
//
// All `export fn` are auto-discovered by zcuda's build_helpers.discoverKernels().
// No manual registration needed — just use export fn.
//
// Kernels:
//   1. vectorAdd    — element-wise f32 addition
//   2. saxpy        — y[i] = a * x[i] + y[i]
//   3. tiledMatmul  — tiled shared-memory matrix multiply (TILE=16)

const cuda = @import("zcuda_kernel");
const smem = cuda.shared_mem;

const TILE: u32 = 16;

/// vectorAdd: C[i] = A[i] + B[i]
export fn vectorAdd(
    A: [*]const f32,
    B: [*]const f32,
    C: [*]f32,
    n: u32,
) callconv(.kernel) void {
    const i = cuda.blockIdx().x * cuda.blockDim().x + cuda.threadIdx().x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

/// saxpy: y[i] = a * x[i] + y[i]
export fn saxpy(
    x: [*]const f32,
    y: [*]f32,
    a: f32,
    n: u32,
) callconv(.kernel) void {
    const i = cuda.blockIdx().x * cuda.blockDim().x + cuda.threadIdx().x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

/// tiledMatmul: C = A * B using tiled shared-memory algorithm.
///
/// Each thread block computes a TILE×TILE sub-matrix of C.
/// Demonstrates: SharedArray, __syncthreads, 2D thread blocks.
///
/// Layout: row-major. A[M×K], B[K×N], C[M×N].
export fn tiledMatmul(
    A: [*]const f32,
    B: [*]const f32,
    C: [*]f32,
    M: u32,
    N: u32,
    K: u32,
) callconv(.kernel) void {
    // Single shared-memory block for both tiles (avoids comptime aliasing)
    const tiles = smem.SharedArray(f32, TILE * TILE * 2);
    const sa = tiles.ptr()[0 .. TILE * TILE];
    const sb = tiles.ptr()[TILE * TILE .. TILE * TILE * 2];

    const tx = cuda.threadIdx().x;
    const ty = cuda.threadIdx().y;
    const row = cuda.blockIdx().y * TILE + ty;
    const col = cuda.blockIdx().x * TILE + tx;

    var sum: f32 = 0.0;

    var t: u32 = 0;
    while (t * TILE < K) : (t += 1) {
        // Load tile of A into shared memory
        const a_col = t * TILE + tx;
        sa[ty * TILE + tx] = if (row < M and a_col < K) A[row * K + a_col] else 0.0;

        // Load tile of B into shared memory
        const b_row = t * TILE + ty;
        sb[ty * TILE + tx] = if (b_row < K and col < N) B[b_row * N + col] else 0.0;

        cuda.__syncthreads();

        // Accumulate partial dot product
        for (0..TILE) |kk| {
            sum += sa[ty * TILE + kk] * sb[kk * TILE + tx];
        }

        cuda.__syncthreads();
    }

    if (row < M and col < N) {
        C[row * N + col] = sum;
    }
}
