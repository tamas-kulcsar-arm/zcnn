// SPDX-License-Identifier: BSD-3-Clause

#include "allocator.h"
#include "command.h"
#include "datareader.h"
#include "dma_buf.h"
#include "gpu.h"
#include "net.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <math.h>
#include <memory>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

// Only the synthetic producer writes pixels through a CPU mapping. The importer
// sees an fd, and the test reads back only the small output tensors.
struct Slot
{
    Slot() : fd(-1)
    {
    }
    ~Slot()
    {
        if (fd >= 0)
            close(fd);
    }

    int allocate(int heap)
    {
        dma_heap_allocation_data allocation = {};
        allocation.len = 4096;
        allocation.fd_flags = O_RDWR | O_CLOEXEC;
        if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &allocation) < 0)
        {
            perror("DMA_HEAP_IOCTL_ALLOC");
            return -1;
        }
        fd = (int)allocation.fd;
        return 0;
    }

    int sync_write(unsigned int phase) const
    {
        dma_buf_sync sync = {};
        sync.flags = DMA_BUF_SYNC_WRITE | phase;
        while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) < 0)
        {
            if (errno == EINTR || errno == EAGAIN)
                continue;
            perror("DMA_BUF_IOCTL_SYNC");
            return -1;
        }
        return 0;
    }

    int fill(const unsigned char* bytes, size_t count) const
    {
        void* mapping = mmap(0, 4096, PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapping == MAP_FAILED)
        {
            perror("mmap DMA-BUF");
            return -1;
        }
        int ret = sync_write(DMA_BUF_SYNC_START);
        if (ret == 0)
        {
            memcpy(mapping, bytes, count);
            ret = sync_write(DMA_BUF_SYNC_END);
        }
        if (munmap(mapping, 4096) < 0)
        {
            perror("munmap DMA-BUF");
            return -1;
        }
        return ret;
    }

    int fd;

private:
    Slot(const Slot&);
    Slot& operator=(const Slot&);
};

static int test_nv12(int heap, const ncnn::VulkanDevice* vkdev, bool split)
{
    Slot y, uv;
    if (y.allocate(heap) || (split && uv.allocate(heap)))
        return 1;

    // Odd dimensions, unaligned plane starts, independent pitches, sentinel padding.
    ncnn::DmaBufImageInfo info;
    info.width = info.height = 3;
    info.format = ncnn::DmaBufImageInfo::NV12;
    info.modifier = 0;
    info.matrix = ncnn::DmaBufImageInfo::BT601;
    info.full_range = true;
    info.planes[0].fd = y.fd;
    info.planes[0].offset = 1;
    info.planes[0].stride = 5;
    info.planes[1].fd = split ? uv.fd : y.fd;
    info.planes[1].offset = split ? 3 : 31;
    info.planes[1].stride = 7;

    ncnn::VkBlobAllocator blob(vkdev);
    ncnn::VkStagingAllocator staging(vkdev);
    ncnn::Net net;
    net.set_vulkan_device(vkdev);
    net.opt.use_vulkan_compute = true;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_packing_layout = false;
    net.opt.workspace_vkallocator = net.opt.blob_vkallocator = &blob;
    net.opt.staging_vkallocator = &staging;
    const char* graph = "7767517\n2 2\nInput input 0 1 in\nReLU relu 1 1 in out\n";
    ncnn::DataReader weights;
    if (net.load_param_mem(graph) || net.load_model(weights) || !net.opt.use_vulkan_compute || net.layers().size() != 2 || !net.layers()[1]->support_vulkan)
    {
        fprintf(stderr, "Cannot load Vulkan ReLU graph\n");
        return 1;
    }

    ncnn::DmaBufTransform transform;
    transform.width = transform.height = 3;
    transform.mean[0] = transform.mean[1] = transform.mean[2] = 128.f;
    transform.norm[0] = 0.5f;
    transform.norm[1] = 1.f;
    transform.norm[2] = 2.f;
    ncnn::ImportDmaBufPipeline pipeline(vkdev);
    if (pipeline.create(transform, net.opt))
        return 1;

#if NCNN_INT8
    // Test both multiplier layouts on values away from rounding boundaries.
    ncnn::DmaBufTransform quantized = transform;
    quantized.int8_scale_count = split ? 3 : 1;
    quantized.int8_scale[0] = 2.f;
    quantized.int8_scale[1] = 1.75f;
    quantized.int8_scale[2] = 0.75f;
    ncnn::ImportDmaBufPipeline int8_pipeline(vkdev);
    if (int8_pipeline.create(quantized, net.opt))
        return 1;
    ncnn::Mat scales(quantized.int8_scale_count, quantized.int8_scale);
    ncnn::Option cpu;
    cpu.num_threads = 1;
    cpu.use_packing_layout = false;
#endif

    ncnn::VkDmaBufImage image(vkdev);
    std::weak_ptr<int> pending;
    for (int frame = 0; frame < 2; frame++)
    {
        // Reuse the same allocation only after submit_and_wait completed its last read.
        if (!pending.expired())
        {
            fprintf(stderr, "Capture lease retained past command destruction\n");
            return 1;
        }
        unsigned char luminance[64], chroma[64];
        memset(luminance, 0xe7, sizeof(luminance));
        memset(chroma, 0xe7, sizeof(chroma));
        unsigned char* pairs = (split ? chroma : luminance) + info.planes[1].offset;
        for (int j = 0; j < 3; j++)
            for (int i = 0; i < 3; i++)
                luminance[1 + j * 5 + i] = (unsigned char)(80 + 20 * i + 17 * j + 55 * frame);
        for (int j = 0; j < 2; j++)
            for (int i = 0; i < 2; i++)
            {
                pairs[j * 7 + 2 * i] = (unsigned char)(110 + 20 * i + 7 * frame);
                pairs[j * 7 + 2 * i + 1] = (unsigned char)(143 - 7 * j - 4 * frame);
            }
        if (y.fill(luminance, sizeof(luminance)) || (split && uv.fill(chroma, sizeof(chroma))))
            return 1;
        if (frame == 0 && image.create(info))
        {
            fprintf(stderr, "Failed to import %s NV12 allocation\n", split ? "split" : "shared");
            return 1;
        }

        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat input, output;
        ncnn::Extractor ex = net.create_extractor();
        std::shared_ptr<int> lease = std::make_shared<int>(frame);
        pending = lease;
        if (cmd.record_import_dma_buf(&pipeline, image, input, net.opt, lease) || ex.input("in", input))
            return 1;
        lease.reset();
        if (pending.expired())
        {
            fprintf(stderr, "Capture lease released before submission\n");
            return 1;
        }
        input.release(); // Allow ReLU to consume its only tensor in place.
        if (ex.extract("out", output, cmd) || output.empty())
            return 1;
        ncnn::Mat result;
        cmd.record_download(output, result, net.opt);
        if (cmd.submit_and_wait() || result.empty() || result.dims != 3 || result.w != 3 || result.h != 3 || result.c != 3 || result.elempack != 1 || result.elemsize != sizeof(float))
            return 1;

        ncnn::Mat normalized(3, 3, 3);
        for (int j = 0; j < 3; j++)
            for (int i = 0; i < 3; i++)
            {
                float luma = luminance[1 + j * 5 + i];
                int pair = (j / 2) * 7 + (i / 2) * 2;
                float u = pairs[pair] - 128.f;
                float v = pairs[pair + 1] - 128.f;
                float rgb[] = {luma + 1.402f * v, luma - 0.344136f * u - 0.714136f * v, luma + 1.772f * u};
                for (int c = 0; c < 3; c++)
                {
                    float value = (rgb[c] - transform.mean[c]) * transform.norm[c];
                    normalized.channel(c).row(j)[i] = value;
                    float expected = fmaxf(0.f, value);
                    float actual = result.channel(c).row(j)[i];
                    if (!(fabsf(actual - expected) < 0.0002f))
                    {
                        fprintf(stderr, "split=%d frame=%d pixel=(%d,%d) channel=%d expected=%g got=%g\n", split, frame, i, j, c, expected, actual);
                        return 1;
                    }
                }
            }

#if NCNN_INT8
        // The producer still owns this completed frame. Read it again after the
        // ReLU submission, comparing signed bytes before any activation.
        ncnn::Mat reference, actual;
        ncnn::quantize_to_int8(normalized, reference, scales, cpu);
        ncnn::VkMat tensor;
        ncnn::VkCompute quantize(vkdev);
        if (reference.empty() || quantize.record_import_dma_buf(&int8_pipeline, image, tensor, net.opt))
            return 1;
        quantize.record_clone(tensor, actual, net.opt);
        if (quantize.submit_and_wait() || actual.empty() || actual.dims != 3 || actual.w != 3 || actual.h != 3 || actual.c != 3 || actual.elempack != 1 || actual.elemsize != 1)
            return 1;
        for (int c = 0; c < 3; c++)
        {
            // Each channel has nine active bytes followed by alignment padding.
            if (memcmp(reference.channel(c).data, actual.channel(c).data, 9) != 0)
            {
                fprintf(stderr, "INT8 mismatch split=%d frame=%d channel=%d\n", split, frame, c);
                return 1;
            }
        }
#endif
    }
#if NCNN_INT8
    fprintf(stderr, "PASS %s NV12 -> INT8 (%d scales), exact ncnn quantizer match\n", split ? "split" : "shared", quantized.int8_scale_count);
#endif
    fprintf(stderr, "PASS %s NV12 -> Vulkan ReLU, two frames on one import\n", split ? "split" : "shared");
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    char* end = 0;
    long gpu = argc > 1 ? strtol(argv[1], &end, 10) : ncnn::get_default_gpu_index();
    if (argc > 3 || (argc > 1 && (end == argv[1] || *end || gpu < 0 || gpu > INT_MAX)))
    {
        fprintf(stderr, "Usage: %s [GPU_INDEX [HEAP_DEVICE]]\n", argv[0]);
        return 2;
    }
    const char* path = argc > 2 ? argv[2] : "/dev/dma_heap/system";
    const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device((int)gpu);
    if (!vkdev || !vkdev->is_valid() || !ncnn::VkDmaBufImage::supported(vkdev))
    {
        fprintf(stderr, "SKIP GPU %ld lacks Vulkan DMA-BUF import support\n", gpu);
        return 77;
    }
    int heap = open(path, O_RDONLY | O_CLOEXEC);
    if (heap < 0)
    {
        perror(path);
        return 77;
    }
    int ret = test_nv12(heap, vkdev, false) || test_nv12(heap, vkdev, true);
    close(heap);
    ncnn::destroy_gpu_instance();
    return ret;
}
