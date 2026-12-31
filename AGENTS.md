# ZCNN on Linux

This is a fork of ncnn. Work from **this repository** for the Linux DMA-BUF importer.
Inside a MiniPipes checkout this directory is usually `var/zcnn`, a separate Git
repository ignored by the parent. Check `git status -sb`, `git remote -v` and
`git rev-parse HEAD` here first. Preserve local changes. The implementation started
from `cf0943136910640749827a1af2faa267ff0e3981`. Verify that `src/dma_buf.h`
exists before building. A stock checkout at that base lacks the patch.

## Next task on SteamOS

Read the [Linux DMA-BUF guide](docs/how-to-use-and-FAQ/use-ncnn-with-linux-dma-buf.md).
It contains the complete build, probe commands, known limitations and failure diagnosis.
First establish correctness on a real Linux Vulkan device, ideally AMD RADV on x86-64.
Use a standalone build here. MiniPipes' current `scripts/build-zcnn.sh` builds a CPU
SDK with Vulkan disabled and renames the C++ namespace. In this repository the CMake
target, headers and namespace still use `ncnn`.

1. Record OS, kernel, driver, GPU, available devices and selected camera modes.
   Verify the GPU inside the environment that will run the probes.
2. Build all four targets with `NCNN_LINUX_DMABUF=ON`, `NCNN_VULKAN=ON`,
   `NCNN_INT8=ON` and `NCNN_BUILD_TESTS=ON`. Run the descriptor test, then the
   ordinary Vulkan shader test. Verify exact INT8 bytes and the first convolution
   with both FP32 and prequantized input.
3. Exercise shared and split NV12 DMA-BUF imports through Vulkan ReLU with
   `test_dma_buf_gpu`. Run `test_dma_buf_camera` with an authorized V4L2 capture device
   and supported YUYV or NV12 mode. They are independent. If the heap is unavailable,
   still test the camera. Exit 77 means skipped. Never count that as a pass.
4. Reproduce failures at the lowest failing stage. Capture the first failing call,
   relevant Vulkan result or errno, device capabilities and buffer layout. Add a
   regression test for fixes. Run with validation layers, repeat with multiple reused
   slots and check for stale frames, unexpected CPU transfers and growing FD counts.
5. Update the guide's verification record with commands, versions, pass/fail/skip,
   evidence and remaining blockers. Keep logs in an ignored build directory. Avoid
   committing captured frames, machine-specific paths, drivers or generated SDKs.

## Invariants for fixes

- Keep this Linux feature opt-in. Preserve default CPU builds, existing Vulkan paths
  and Android hardware buffer support. Use the same Vulkan device as the network.
- The importer reads known linear storage via Vulkan buffers. Never map input pixels,
  stage them through host memory or silently fall back to CPU processing. Reject
  unknown modifiers. Do not infer linear storage from a file descriptor alone.
- Borrow the caller's FDs. Vulkan consumes a duplicate on successful allocation.
  Cache by pool generation and slot. Numeric FD values can be recycled.
- Wait for a complete producer frame. Acquire and release foreign ownership around
  the compute read. Keep both the import and actual capture slot lease valid until
  GPU completion. An FD duplicate cannot prevent camera reuse. Requeue a live slot
  on its owner's thread after completion. Retire a failed pool safely.
- Keep the CPU-free input path measurable separately from GPU output readback,
  downstream model fallbacks, camera driver internals and display work. Use the tiny
  test graph before attempting a real model.
- INT8 is opt-in via `DmaBufTransform::int8_scale_count`. Preserve the symmetric
  ncnn quantizer and its calibrated input multiplier. A stock INT8 convolution
  consumes one activation scale. Compare active bytes only, excluding channel padding.

## Source map

| Concern | Files |
| --- | --- |
| Feature switch, shader generation and installation | `CMakeLists.txt`, `src/CMakeLists.txt`, `src/platform.h.in` |
| Vulkan discovery and compatibility declarations | `src/gpu.h`, `src/gpu.cpp`, `src/vulkan_header_fix.h` |
| Public types, bounds, import and tensor preparation | `src/dma_buf.h`, `src/dma_buf.cpp` |
| Ownership barriers, lifetime and dispatch | `src/command.h`, `src/command.cpp` |
| Fused conversion, normalization and INT8 output | `src/convert_dma_buf.comp`, `src/dma_buf_shader.h` |
| Descriptor, shader, heap and camera tests | `tests/test_dma_buf*.cpp`, `tests/dma_buf_int8_conv.h`, `tests/CMakeLists.txt` |

The initial macOS verification covered cross-compilation, descriptor checks and
shader arithmetic. **Real Linux FD import, queue ownership and camera reuse remain
unverified.** MiniPipes integration is a separate follow-up after the standalone path
works. Keep RAW and the pipeline engine independent of Vulkan.
