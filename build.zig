// build.zig — zcuda-demo downstream build script
//
// Pattern: README.md Step 2, Option A (hardcoded flags) + kernel discovery.
// @import("zcuda") in build.zig refers to the dependency's build.zig,
// which exports `pub const build_helpers = @import("build_helpers.zig")`.

const std = @import("std");
const zcuda_build = @import("zcuda");

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // ── 1. Import zcuda dependency (Option A — hardcoded flags) ──────────────
    const zcuda_dep = b.dependency("zcuda", .{
        .target    = target,
        .optimize  = optimize,
        .cublas    = true,   // cuBLAS — for SGEMM/SAXPY benchmark
        .cublaslt  = true,   // cuBLAS LT
        .curand    = true,   // cuRAND
        .nvrtc     = true,   // NVRTC — for Section 1 JIT demo
        .cudnn     = false,
        .cusolver  = false,
        .cusparse  = false,
        .cufft     = false,
        .nvtx      = false,
    });

    const zcuda_mod        = zcuda_dep.module("zcuda");
    const zcuda_bridge_mod = zcuda_dep.module("zcuda_bridge");

    // Access build helpers re-exported from zcuda's build.zig
    const bridge = zcuda_build.build_helpers;

    // ── 2. GPU target + device intrinsics module ──────────────────────────────
    const gpu_arch  = b.option([]const u8, "gpu-arch", "Target GPU SM arch (default: sm_80)") orelse "sm_80";
    const embed_ptx = b.option(bool, "embed-ptx", "Embed PTX in binary") orelse false;

    // One call resolves the full nvptx64 ResolvedTarget from the "sm_XX" string
    const nvptx_target = bridge.resolveNvptxTarget(b, gpu_arch);

    // Device intrinsics module (GPU-side zcuda_kernel, compiled for nvptx64)
    const device_mod = bridge.makeDeviceModule(b, zcuda_dep, nvptx_target, gpu_arch);

    // ── 3. Discover kernels + generate bridges ────────────────────────────────
    const kernel_step = b.step("compile-kernels", "Compile Zig GPU kernels to PTX");

    const kernel_dir = b.option([]const u8, "kernel-dir", "Kernel directory") orelse "src/kernel/";
    const kernels = bridge.discoverKernels(b, kernel_dir);
    const bridge_result = bridge.addBridgeModules(b, kernels, .{
        .embed_ptx        = embed_ptx,
        .zcuda_bridge_mod = zcuda_bridge_mod,
        .zcuda_mod        = zcuda_mod,
        .device_mod       = device_mod,
        .nvptx_target     = nvptx_target,
        .kernel_step      = kernel_step,
        .target           = target,
        .optimize         = optimize,
    });

    // ── 4. Create executable ──────────────────────────────────────────────────
    const exe = b.addExecutable(.{
        .name = "zcuda-demo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target   = target,
            .optimize = optimize,
        }),
    });

    // Wire zcuda binding API
    exe.root_module.addImport("zcuda", zcuda_mod);

    // Link libc + CUDA runtime libraries (required by zcuda binding layer)
    // Note: Zig 0.16.0-dev does not propagate mod.linkSystemLibrary to downstream exe.
    // These must be listed explicitly to match the flags passed to b.dependency("zcuda", ...).
    exe.root_module.link_libc = true;
    exe.root_module.linkSystemLibrary("cuda",     .{});
    exe.root_module.linkSystemLibrary("cudart",   .{});
    exe.root_module.linkSystemLibrary("nvrtc",    .{});
    exe.root_module.linkSystemLibrary("cublas",   .{});
    exe.root_module.linkSystemLibrary("cublasLt", .{});
    exe.root_module.linkSystemLibrary("curand",   .{});

    // Mount all discovered kernel bridge modules
    for (bridge_result.modules) |entry| {
        exe.root_module.addImport(entry.name, entry.module);
        // For disk-mode (non-embedded) PTX, ensure PTX is installed before exe
        if (entry.install_step) |s| {
            b.getInstallStep().dependOn(s);
        }
    }

    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    const run_step = b.step("run", "Build and run the demo");
    run_step.dependOn(&run_cmd.step);
}
