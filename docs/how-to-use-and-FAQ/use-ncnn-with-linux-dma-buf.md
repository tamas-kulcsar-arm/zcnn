# Linux DMA-BUF input for Vulkan

This optional ZCNN path follows the [Android hardware buffer pattern](use-ncnn-with-android-hardware-buffer.md).
A producer supplies memory, a reusable Vulkan pipeline converts an image, and a
`VkCompute` command sends the resulting `VkMat` to an extractor. Linux supplies
file descriptors and explicit plane layouts. The shader reads linear storage buffers.

```text
V4L2 capture pool                 ZCNN on one Vulkan device
  slot N ── EXPBUF once ────────► VkDmaBufImage cached for slot N
  DQBUF ────────────────────────► acquire foreign buffer ownership
                                    │
                                    ├─ read camera bytes directly
                                    ├─ one compute dispatch into a new CHW VkMat
                                    └─ release foreign buffer ownership
                                              │
                                    Vulkan model layers
                                              │
  QBUF ◄───────────────────────── submit_and_wait succeeds
```

**Zero copy applies to input transport.** The importer never maps source pixels on
the CPU and performs no upload or intermediate full-frame copy. Pixel conversion
writes the model's own tensor on the GPU. It does not alias a YUV frame as a float
tensor. The camera driver may copy internally. A model with CPU layers can also
introduce transfers. Measure those independently.

## Build on Linux

Run these commands in the ZCNN checkout. The current MiniPipes SDK script builds
a separate CPU configuration. Use a fresh build directory so an old SDK cache
cannot override these settings. Keep the standard library, strings, Input and
ReLU layers enabled. For the INT8 checks, also keep the default Quantize and
Convolution layers enabled.

```sh
git status -sb
git rev-parse HEAD
git submodule update --init --recursive glslang
git submodule status glslang

cmake -S . -B build-linux-dmabuf \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DNCNN_VULKAN=ON -DNCNN_LINUX_DMABUF=ON -DNCNN_SIMPLEVK=ON -DNCNN_INT8=ON \
  -DNCNN_BUILD_TESTS=ON -DNCNN_BUILD_TOOLS=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF
cmake --build build-linux-dmabuf --parallel 4 --target \
  test_dma_buf test_dma_buf_shader test_dma_buf_gpu test_dma_buf_camera
```

Use a recent C++ compiler, CMake, Git, make or Ninja and Linux userspace headers
including `linux/dma-heap.h`, `linux/dma-buf.h` and `linux/videodev2.h`.
The bundled loader still needs a working Vulkan driver at runtime. The original
base pins glslang at `5017667d5a5300dff6aab57db1931a495ff9a10c`.
For a second build with system headers and loader, install Vulkan development
files, repeat both CMake commands with a different build directory and set
`-DNCNN_SIMPLEVK=OFF`. The importer defaults to OFF. Enabling it requires Linux,
Vulkan and the standard C++ library.

### SteamOS and rootless Podman

First check the host, then repeat in the environment where the binaries run.
Use the hardware GPU reported by ZCNN. A software Vulkan device alone cannot
verify the AMD path. GPU indices in different tools can differ.

```sh
uname -a
cat /etc/os-release
id
ls -l /dev/dri/render* /dev/dma_heap/* /dev/video*
vulkaninfo --summary
vulkaninfo | grep -E 'deviceName|driverName|driverInfo|VK_KHR_external_memory_fd|VK_EXT_external_memory_dma_buf|VK_EXT_queue_family_foreign'
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
```

In an Ubuntu development container the relevant packages include `build-essential`,
`cmake`, `git`, `linux-libc-dev`, `libvulkan1`, `mesa-vulkan-drivers`,
`vulkan-tools`, `vulkan-validationlayers`, `v4l-utils` and optionally
`libvulkan-dev`. Check the image for them. The host supplies the kernel driver,
device nodes and permissions. An image cannot create a missing DMA heap.

For example, set `IMAGE` to your existing development image and adjust device
names to match the host. Pass only the devices being tested. Omit the heap or
camera line if absent. `--group-add keep-groups` needs a compatible runtime such
as crun when access comes from supplementary groups.

```sh
podman run --rm -it --userns=keep-id --group-add keep-groups \
  --device /dev/dri/renderD128 \
  --device /dev/video0 \
  --device /dev/dma_heap/system \
  -v "$PWD:/work/zcnn" -w /work/zcnn "$IMAGE" sh
```

Use a separate build directory per toolchain. A native hardware pass is helpful
when isolating container permissions and driver mismatches.

## Test in four stages

Only the first test is registered with CTest. The other targets require explicit
execution. Run each independently and retain its exit status. A return of 77 from
a probe means a prerequisite was unavailable. The camera probe returns nonzero
for unsupported devices or modes. Record the reason with the result.

### 1. Descriptor validation

```sh
ctest --test-dir build-linux-dmabuf -R '^test_dma_buf$' --output-on-failure
```

Checks pitches, odd dimensions, overflow, unknown modifiers, invalid transforms
and normalization. No device or real FD is required.

### 2. Conversion shader and graph

```sh
build-linux-dmabuf/tests/test_dma_buf_shader
```

Uses ordinary uploaded fixture buffers to isolate the shader from external-memory
support. Checks eight source formats, unaligned rows, crop, bilinear sampling,
letterbox, BGR order, normalization and channel padding in FP32 and, if supported,
FP16. A separate FP32 pass feeds the tensor directly to Vulkan ReLU.

With INT8 enabled, expect exact agreement with `ncnn::quantize_to_int8` for all
active bytes, including one- and three-scale inputs, sign, half-integer ties,
saturation, grayscale and odd row widths. The test forces packed word stores
and also runs native byte stores when supported. A 1 × 1 Vulkan INT8 convolution
compares direct INT8 input with the same model fed FP32. Both outputs must match
and the direct path must record fewer workgroups. The exact counts depend on the
device. This stage does not exercise the Linux importer.

### 3. Known pixels in real DMA-BUFs

```sh
build-linux-dmabuf/tests/test_dma_buf_gpu
# Or choose the ZCNN device index and an accessible heap explicitly.
build-linux-dmabuf/tests/test_dma_buf_gpu 0 /dev/dma_heap/system
```

The synthetic producer maps a heap allocation for a synchronized CPU write, then
unmaps it. The importer sees only the descriptor. The test processes two distinct
3 × 3 NV12 frames on a cached import, then repeats with separate Y and UV allocations.
It checks offsets, pitches, numeric output through Vulkan ReLU and retention of a
per-frame lease. Expect two PASS lines for shared and split storage. With INT8
enabled, two further PASS lines check fused quantization against ncnn's CPU
quantizer for those same DMA-BUFs. A missing heap
does not preclude camera export. A successful heap import proves only this exporter
works on this device.

### 4. Real camera pool

Only run with a camera the user intends to test. Select an advertised progressive,
single-planar mode. The device argument is mandatory. The final arguments are
width, height, frame count and optional GPU index.

```sh
build-linux-dmabuf/tests/test_dma_buf_camera /dev/video0 yuyv 640 480 30
build-linux-dmabuf/tests/test_dma_buf_camera /dev/video0 nv12 1280 720 120 0
```

The probe requests a driver pool with `V4L2_MEMORY_MMAP` and exports every slot
with [VIDIOC_EXPBUF](https://docs.kernel.org/userspace-api/media/v4l/vidioc-expbuf.html).
It never calls `mmap` on those slots. It closes the exported FD after Vulkan import,
checks the payload after dequeue, reads back only the converted 160 × 90 RGB tensor
for diagnostics, waits for completion and requeues the slot. There is no model,
window or image file in this probe.

Look for the requested frame count, reused slots, plausible RGB means and changes
when the scene changes. Test at least 500 frames, then stop and reopen the device.
Look for stable FD counts after warm-up using `ls /proc/PID/fd | wc -l` with the
actual PID. Inspect `/proc/PID/fdinfo` to identify DMA-BUFs. For transfer evidence,
trace the exported FDs and their duplicates using `strace -f -yy -e trace=ioctl,fcntl,close,mmap,munmap`
before the camera command. Vulkan may map unrelated host-visible buffers for output.
Check the **camera allocation** specifically. Measure performance separately with
tracing, validation and test readback disabled.

## Use from C++

See [the heap test](../../tests/test_dma_buf_gpu.cpp) for a complete in-memory
network and [the camera probe](../../tests/test_dma_buf_camera.cpp) for the V4L2
lifetime. Include `dma_buf.h`, `command.h`, `gpu.h` and `net.h`. Check
`ncnn::VkDmaBufImage::supported(dev)` before importing. Select the same device
with `net.set_vulkan_device(dev)` before loading a model. Set
`net.opt.use_vulkan_compute = true` and configure the blob, workspace and staging
Vulkan allocators. Start in FP32 with FP16 storage, packing and arithmetic disabled.
Check the model load result and actual Vulkan layer support.

For a 1280 × 720 linear, limited-range BT.709 NV12 frame in one allocation, with
producer-supplied byte pitches and UV offset, this example prepares a 416 × 416
BGR tensor with centered padding. Adapt the transform to the model. In particular,
use the same rounding, padding origin, color order and normalization as its reference
preprocessor. Keep the resolved geometry for mapping detections back to the source.

```cpp
// Once per stable capture slot, with a producer FD valid during create().
ncnn::DmaBufImageInfo frame;
frame.width = 1280;
frame.height = 720;
frame.format = ncnn::DmaBufImageInfo::NV12;
frame.matrix = ncnn::DmaBufImageInfo::BT709;
frame.full_range = false;
frame.modifier = 0; // The producer guarantees linear layout.
frame.planes[0].fd = frame.planes[1].fd = fd;
frame.planes[0].stride = y_pitch;
frame.planes[1].stride = uv_pitch;
frame.planes[1].offset = uv_offset;
ncnn::VkDmaBufImage image(dev);
if (image.create(frame)) return -1;

// Once per transform, precision and device, shared across slots.
ncnn::DmaBufTransform t;
t.width = t.height = 416;
t.content_width = 416;
t.content_height = 234;
t.top = 91;
t.pad = 114.f;
t.output_type = ncnn::DmaBufTransform::BGR;
if (t.validate(frame)) return -1;
ncnn::ImportDmaBufPipeline pipeline(dev);
if (pipeline.create(t, net.opt)) return -1;

// Per completed frame. slot_lease is a shared_ptr retaining the dequeued slot.
ncnn::VkCompute cmd(dev);
ncnn::VkMat input, output;
ncnn::Extractor ex = net.create_extractor();
if (cmd.record_import_dma_buf(&pipeline, image, input, net.opt, slot_lease))
    return -1;
if (ex.input("in", input)) return -1;
if (ex.extract("out", output, cmd) || output.empty()) return -1;
if (cmd.submit_and_wait()) return -1;
// output stays on the GPU. The producer may now reuse its slot.
```

Replace the example blob names with the model's actual ones. For CPU result
parsing, call `cmd.record_download(output, result, net.opt)` before submission
and access the resulting `ncnn::Mat` only after successful completion.

### Direct INT8 input

The default `int8_scale_count = 0` preserves FP32 or FP16 input, even if a model
has quantized weights. Enable direct quantization only when the first consumer
accepts signed INT8 activations with known calibration. For example, before
`t.validate(frame)` and `pipeline.create(t, net.opt)` above, set the multiplier
from the first quantized convolution's input calibration.

```cpp
t.int8_scale_count = 1;
t.int8_scale[0] = 2.f; // Example from the test graph. Use your model's actual value.
```

In this fork, `Convolution_vulkan::forward_int8` skips its Quantize pass when
the input already has eight bits per element. Supply the layer's
`bottom_blob_int8_scales[0]` multiplier. Weight scales serve a different
purpose. Keep the same color order, padding and normalization as calibration.
The importer does not infer a scale from the model. A wrong multiplier can
produce plausible but incorrect results.

For consumers that explicitly support per-channel activations, RGB and BGR
accept a count of three with multipliers in **output** order. Gray accepts one.
All active multipliers must be finite and positive. The shader computes
`(pixel - mean[c]) * norm[c]` in FP32, multiplies by the selected scale, rounds
ties away from zero and saturates to the ncnn range `[-127, 127]`. The zero
point is fixed at zero. Asymmetric and unsigned quantization are unsupported.
Comparison uses FP32 preprocessing as the reference. Intermediate FP16 rounding
can change values near a threshold.

The shader writes a signed-byte pack1 tensor in the same dispatch as conversion.
If native byte stores are unavailable or disabled, each invocation owns a
32-bit word containing up to four adjacent pixels in the same channel, including
across row boundaries. Both paths use the same planar layout and channel stride.
Scales are pipeline specialization constants. Recreate the pipeline when they
change. With `NCNN_INT8=OFF`, validation rejects nonzero scale counts.

### Layout and ownership contract

- Input formats are GRAY, RGB, BGR, RGBA, BGRA, NV12, I420 and YUY2 (YUYV).
  The shader handles progressive 8-bit components, with packed names in memory order.
  YUY2 needs even width. Alpha is ignored. Chroma uses the containing subsampled
  group. Color conversion supports BT.601, BT.709 and BT.2020 coefficients with
  full or limited range. Set the metadata explicitly. Defaults are BT.601 and full
  range. No transfer-function, chroma-location or HDR correction is performed.
- Give each plane its actual offset, byte pitch and FD. Reuse the same integer FD
  for planes in one allocation. Separate allocations are supported. UV can start
  well beyond visible luma rows. Unknown or nonzero DRM modifiers are rejected.
  Tiled/compressed layouts need a different import path. Never mark them linear
  to bypass validation.
- Dimensions are limited to 65535 per axis, with 32-bit byte addressing. The
  descriptor range rounds the last active byte up to 16 bytes for ncnn. The FD's
  reported size must cover this span and the Vulkan buffer memory requirements.
  Storage buffer range limits apply independently to the inputs and tensor.
- The [DMA-BUF import](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_external_memory_dma_buf.html)
  creates one read-only shader binding per logical plane. The implementation uses
  one buffer per distinct allocation. The caller owns its FDs. Each successful
  [Vulkan memory import](https://docs.vulkan.org/refpages/latest/refpages/source/VkImportMemoryFdInfoKHR.html)
  consumes a close-on-exec duplicate. Rebuild cached imports when the pool or
  layout changes, even when the kernel recycles an FD number.
- Crop and output extents of zero use the remaining image or rectangle. Resize
  uses pixel-center bilinear sampling by default or nearest sampling with
  `bilinear = false`. Output is RGB, BGR or gray in planar pack1 FP32, FP16 or INT8
  storage. Use the tensor's `cstep` for channel spacing. Normalization is
  `(pixel - mean[c]) * norm[c]`, including letterbox pixels. Default mean is
  zero and norm is one. BF16 and rotated outputs are outside this path.
- A [foreign queue ownership transfer](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_queue_family_foreign.html)
  does not wait for an unfinished camera frame. The producer must supply a ready
  frame via DQBUF or a completed producer fence. There is no automatic sync-file
  semaphore import/export. Follow the [Linux DMA-BUF synchronization rules](https://docs.kernel.org/driver-api/dma-buf.html)
  for any CPU access in a test producer.
- Keep the device alive longer than the images, pipelines, allocators, tensors and
  commands. Keep the conversion pipeline and allocators alive through submission.
  The command holds the imported allocation and optional frame lease. If the lease
  is omitted, the caller must prevent reuse until completion. Keep the destination
  until the extractor owns it or submission completes. Never use one slot in
  concurrent submissions.
- On a recording error, discard the unsubmitted command. On a submission or
  device failure, stop capture and retire the affected pool until GPU work has
  safely ended. Do not treat an error as a successful completion. A lease deleter
  should schedule return on the capture thread and ignore retired slots.

## Diagnosing Linux failures

Run the failing probe with the system Vulkan loader and validation layers if
available. Confirm the layer loaded. Check that `NCNN_VULKAN_DRIVER` is not
overriding the loader. Enable synchronization validation in the layer settings
for ownership and barrier issues.

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  build-linux-dmabuf/tests/test_dma_buf_gpu 0 /dev/dma_heap/system
```

| First failure | What to check |
| --- | --- |
| No hardware GPU | Compare host and container `vulkaninfo`, the render node, group membership, ICD and architecture. Use the GPU name printed by ncnn. |
| Shader compilation or wrong output | Check the pinned glslang revision, four storage bindings, 25 push constants and channel padding. Compare FP32 before FP16. The shader probe isolates this from the importer. |
| INT8 mismatch | Check the input multiplier, normalization, channel order and tensor stride. Compare only active bytes. Force `opt.use_int8_storage = false` to isolate the packed-store path. Verify that the first layer accepts prequantized input. |
| `VkDmaBufImage::supported` is false | Check `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`, `VK_EXT_queue_family_foreign`, external-buffer query support and storage-buffer importability. Log `import_features` in `src/dma_buf.cpp`. An extension alone does not guarantee a compatible allocation. Preserve correct foreign ownership semantics. |
| Missing heap or `EACCES` | Check available device nodes, group access and kernel support. Try the independent camera path. A regular file or plain memfd cannot stand in for a DMA-BUF. |
| `VIDIOC_S_FMT` or `VIDIOC_EXPBUF` | Verify exact YUYV/NV12 mode, progressive single-planar capture, and export support. MJPEG requires decoding. Record the camera driver and negotiated layout. If export is unsupported, investigate a separately allocated pool via `V4L2_MEMORY_DMABUF` as a follow-up. |
| `vkGetMemoryFdPropertiesKHR`, allocation or bind | Compare exporter, FD size, active plane spans, `maxStorageBufferRange`, Vulkan size and alignment, FD and buffer memory type masks, and dedicated allocation flags. Record the exact VkResult. A camera exporter can fail when a heap works, or vice versa. |
| Wrong colors or lines | Check YUYV order, UV offsets, row pitches, color matrix and range, bytes used, odd crop origin and tensor `cstep`. Compare a known pattern before live scenes. |
| Stale frames or device loss | Verify producer completion, one acquire/release pair per allocation, the correct queue family, no slot reuse before fence completion and no stale import after restart. Check push descriptors and deferred recording separately. |
| Unexpected upload or low throughput | Trace frame FD mappings, command copies and model CPU fallback. Separate input conversion, model execution, output download and display. Disable test readback for timings. |

## Follow-up in MiniPipes

Once the standalone import passes, coordinate changes in the separate MiniPipes
repository. The existing `backend` selection alone does not activate this path.

1. Pin the verified ZCNN revision in `scripts/build-zcnn.sh`. Update the shared SDK
   builder to enable Vulkan and this feature only for the requested Linux ZCNN
   build. Package glslang and other static link dependencies, preserve namespace
   separation, and verify both runtimes can coexist. Keep ordinary ncnn as default.
2. Inspect `plugins/v4l2-source/v4l2_source.cpp`. Provide exported DMA-BUF-backed
   RAW buffers with actual plane layouts, color information, pool identity and
   capture leases. Keep the CPU path available. Requeue on the owner thread only
   after the final live lease ends. Bound retained images to preserve capture slots.
3. In the ZCNN adapter for `plugins/shared/ncnn/ncnn_session.cpp`, translate
   RAW descriptors and model preprocessing settings. Cache imports per slot and
   retain the packet's storage lease. Use the GPU extractor API above. Report the
   chosen path, unsupported formats and CPU fallback explicitly. Keep Vulkan out
   of portable RAW and the pipeline executor.
4. Start headless with GPU-supported layers. Compare against the existing CPU
   tensor generator and parser using identical inputs. The local custom
   `YoloV5Focus` layer is CPU-only. Port it, fuse its channel rearrangement into
   preprocessing with a compatible graph, or select a Vulkan-compatible model
   before claiming GPU-only YOLOX. Audit decoration and display separately.

## Verification record

| Environment | Result before Linux hardware testing |
| --- | --- |
| Linux x86-64 target, Zig 0.13 cross toolchain, SimpleVK | Built the Vulkan library and linked all four test executables. No Linux runtime was available. |
| Linux x86-64 target, Vulkan 1.3.282 headers | Compiled the importer, GPU and command sources and all four test translation units with SimpleVK disabled. No system-loader run. |
| Apple Silicon M4 Pro, MoltenVK | A temporary test copy relaxed the Linux-only configure guard. The descriptor test passed. The ordinary-buffer shader passed all eight formats in FP32 and FP16, plus FP32 Vulkan ReLU. The shipping guard remains Linux-only. |
| Apple Silicon M4 Pro, MoltenVK, INT8 | Native and packed stores matched ncnn's quantizer byte for byte. The tiny identity convolution returned identical values with three recorded graph workgroups for FP32 and one for direct INT8. This measures only the test graph's recorded work. |
| Apple Silicon CPU-only ZCNN namespace build | `test_net` and `test_mat_pixel` passed with Vulkan disabled. |
| Linux DMA heap and V4L2 | Pending. No evidence yet for actual FD import, foreign ownership transfers, camera reuse or sustained throughput on SteamOS. |
