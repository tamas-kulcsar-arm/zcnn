// SPDX-License-Identifier: BSD-3-Clause
// Opt-in Linux smoke test. Never map or read the camera allocation on the CPU.

#include "allocator.h"
#include "command.h"
#include "dma_buf.h"
#include "gpu.h"
#include "option.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

namespace {

static int control(int fd, unsigned long request, void* arg)
{
    int ret;
    do
    {
        ret = ioctl(fd, request, arg);
    } while (ret < 0 && errno == EINTR);
    return ret;
}

static int failure(const char* operation)
{
    perror(operation);
    return 1;
}

static v4l2_buffer slot(unsigned int index)
{
    v4l2_buffer buffer = {};
    buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buffer.memory = V4L2_MEMORY_MMAP;
    buffer.index = index;
    return buffer;
}

// Keep one import per allocation, not per numeric fd. A later EXPBUF may
// reuse a just-closed fd for a completely different capture slot.
struct Import
{
    Import(const ncnn::VulkanDevice* vkdev, unsigned int length)
        : image(vkdev), length(length), frames(0)
    {
    }
    ncnn::VkDmaBufImage image;
    unsigned int length;
    unsigned int frames;
};

static bool describe(const v4l2_pix_format& pix, ncnn::DmaBufImageInfo& info, unsigned int& required)
{
    const bool nv12 = pix.pixelformat == V4L2_PIX_FMT_NV12;
    const uint64_t row = nv12 ? pix.width : pix.width * 2u;
    const uint64_t rows = nv12 ? pix.height + pix.height / 2 : pix.height;
    const uint64_t last = (rows - 1) * pix.bytesperline + row;
    if (pix.field != V4L2_FIELD_NONE || (pix.width & 1) || (nv12 && (pix.height & 1)) || pix.bytesperline < row || pix.sizeimage < last)
    {
        fprintf(stderr, "Expected progressive linear data, even YUV dimensions and a valid pitch and image size\n");
        return false;
    }
    required = (unsigned int)last;
    info.width = (int)pix.width;
    info.height = (int)pix.height;
    info.format = nv12 ? ncnn::DmaBufImageInfo::NV12 : ncnn::DmaBufImageInfo::YUY2;
    info.modifier = 0; // Single-planar V4L2_PIX_FMT_NV12 and YUYV are linear.
    info.planes[0].offset = 0;
    info.planes[0].stride = pix.bytesperline;
    if (nv12)
    {
        info.planes[1].offset = (size_t)pix.bytesperline * pix.height;
        info.planes[1].stride = pix.bytesperline;
    }

    unsigned int matrix = V4L2_YCBCR_ENC_DEFAULT;
    unsigned int range = V4L2_QUANTIZATION_DEFAULT;
    if (pix.priv == V4L2_PIX_FMT_PRIV_MAGIC)
    {
        matrix = pix.ycbcr_enc;
        range = pix.quantization;
    }
    if (matrix == V4L2_YCBCR_ENC_DEFAULT)
        matrix = V4L2_MAP_YCBCR_ENC_DEFAULT(pix.colorspace);
    if (range == V4L2_QUANTIZATION_DEFAULT)
        range = V4L2_MAP_QUANTIZATION_DEFAULT(false, pix.colorspace, matrix);
    if (matrix == V4L2_YCBCR_ENC_601)
        info.matrix = ncnn::DmaBufImageInfo::BT601;
    else if (matrix == V4L2_YCBCR_ENC_709)
        info.matrix = ncnn::DmaBufImageInfo::BT709;
    else if (matrix == V4L2_YCBCR_ENC_BT2020)
        info.matrix = ncnn::DmaBufImageInfo::BT2020;
    else
    {
        fprintf(stderr, "Unsupported V4L2 YCbCr encoding %u\n", matrix);
        return false;
    }
    info.full_range = range == V4L2_QUANTIZATION_FULL_RANGE;
    fprintf(stderr, "V4L2 colorspace=%u ycbcr_enc=%u quantization=%u minimum_payload=%u\n", pix.colorspace, matrix, range, required);
    return range == V4L2_QUANTIZATION_LIM_RANGE || info.full_range;
}

static int convert(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt, const ncnn::ImportDmaBufPipeline& pipe,
                   const ncnn::VkDmaBufImage& image, const v4l2_buffer& buffer)
{
    ncnn::VkMat tensor;
    ncnn::Mat rgb;
    ncnn::VkCompute cmd(vkdev);
    if (cmd.record_import_dma_buf(&pipe, image, tensor, opt) != 0)
    {
        fprintf(stderr, "DMA-BUF dispatch failed for slot %u\n", buffer.index);
        return 1;
    }

    // Test-only readback of the small output tensor. In an application pass
    // tensor directly to Extractor::input and keep the slot until completion.
    cmd.record_download(tensor, rgb, opt);
    if (cmd.submit_and_wait() != 0 || rgb.empty() || rgb.dims != 3 || rgb.w != 160 || rgb.h != 90 || rgb.c != 3 || rgb.elempack != 1 || rgb.elemsize != sizeof(float))
    {
        fprintf(stderr, "Dispatch or RGB readback failed for slot %u\n", buffer.index);
        return 1;
    }

    double mean[3] = {};
    for (int c = 0; c < 3; c++)
    {
        const float* values = rgb.channel(c);
        for (int i = 0; i < rgb.w * rgb.h; i++)
        {
            if (!(values[i] >= -0.001f && values[i] <= 255.001f))
            {
                fprintf(stderr, "Invalid RGB[%d,%d]=%g for slot %u\n", c, i, values[i], buffer.index);
                return 1;
            }
            mean[c] += values[i];
        }
        mean[c] /= rgb.w * rgb.h;
    }
    fprintf(stderr, "seq=%u slot=%u bytesused=%u RGB mean=%.3f %.3f %.3f\n", buffer.sequence, buffer.index, buffer.bytesused, mean[0], mean[1], mean[2]);
    return 0;
}

static int capture(int fd, const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt, unsigned int format, int width, int height, int frames)
{
    v4l2_capability cap = {};
    if (control(fd, VIDIOC_QUERYCAP, &cap) < 0)
        return failure("VIDIOC_QUERYCAP");
    const unsigned int flags = cap.capabilities & V4L2_CAP_DEVICE_CAPS ? cap.device_caps : cap.capabilities;
    if (!(flags & V4L2_CAP_VIDEO_CAPTURE) || !(flags & V4L2_CAP_STREAMING))
    {
        fprintf(stderr, "Expected a single-planar V4L2 streaming capture device\n");
        return 1;
    }

    v4l2_format request = {};
    request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    v4l2_pix_format& pix = request.fmt.pix;
    pix.width = (unsigned int)width;
    pix.height = (unsigned int)height;
    pix.pixelformat = format;
    pix.field = V4L2_FIELD_NONE;
    if (flags & V4L2_CAP_EXT_PIX_FORMAT)
        pix.priv = V4L2_PIX_FMT_PRIV_MAGIC;
    if (control(fd, VIDIOC_S_FMT, &request) < 0)
        return failure("VIDIOC_S_FMT");
    fprintf(stderr, "%.32s (%.16s) %ux%u fourcc=%c%c%c%c stride=%u sizeimage=%u field=%u\n", (const char*)cap.card, (const char*)cap.driver, pix.width, pix.height,
            pix.pixelformat & 255, (pix.pixelformat >> 8) & 255, (pix.pixelformat >> 16) & 255, pix.pixelformat >> 24, pix.bytesperline, pix.sizeimage, pix.field);
    if (pix.pixelformat != format || pix.width != (unsigned int)width || pix.height != (unsigned int)height)
    {
        fprintf(stderr, "Driver changed the requested format or dimensions. Check v4l2-ctl --list-formats-ext\n");
        return 1;
    }
    ncnn::DmaBufImageInfo info;
    unsigned int required;
    if (!describe(pix, info, required))
        return 1;

    // MMAP selects a driver-allocated capture pool. Only Vulkan imports the storage.
    v4l2_requestbuffers pool = {};
    pool.count = 4;
    pool.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    pool.memory = V4L2_MEMORY_MMAP;
    if (control(fd, VIDIOC_REQBUFS, &pool) < 0)
        return failure("VIDIOC_REQBUFS");
    if (pool.count < 2 || pool.count > VIDEO_MAX_FRAME)
    {
        fprintf(stderr, "Unexpected V4L2 pool size %u\n", pool.count);
        return 1;
    }
    std::vector<Import> slots;
    slots.reserve(pool.count);
    for (unsigned int i = 0; i < pool.count; i++)
    {
        v4l2_buffer buffer = slot(i);
        if (control(fd, VIDIOC_QUERYBUF, &buffer) < 0)
            return failure("VIDIOC_QUERYBUF");
        if (buffer.length < required)
        {
            fprintf(stderr, "Slot %u too short (%u bytes)\n", i, buffer.length);
            return 1;
        }
        slots.emplace_back(vkdev, buffer.length);
        v4l2_exportbuffer exp = {};
        exp.type = pool.type;
        exp.index = i;
        exp.flags = O_CLOEXEC | O_RDWR;
        if (control(fd, VIDIOC_EXPBUF, &exp) < 0)
            return failure("VIDIOC_EXPBUF (camera driver must support DMA-BUF export)");
        info.planes[0].fd = exp.fd;
        if (format == V4L2_PIX_FMT_NV12)
            info.planes[1].fd = exp.fd;
        const int ret = slots[i].image.create(info);
        close(exp.fd); // create() borrows this fd and imports its own duplicate.
        if (ret != 0)
        {
            fprintf(stderr, "Vulkan import failed for V4L2 slot %u (length=%u)\n", i, buffer.length);
            return 1;
        }
        buffer = slot(i);
        if (control(fd, VIDIOC_QBUF, &buffer) < 0)
            return failure("VIDIOC_QBUF");
    }

    ncnn::DmaBufTransform transform;
    transform.width = 160;
    transform.height = 90;
    ncnn::ImportDmaBufPipeline pipe(vkdev);
    if (pipe.create(transform, opt) != 0)
    {
        fprintf(stderr, "Failed to create DMA-BUF conversion pipeline\n");
        return 1;
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (control(fd, VIDIOC_STREAMON, &type) < 0)
        return failure("VIDIOC_STREAMON");
    int completed = 0;
    unsigned int reused = 0;
    while (completed < frames)
    {
        pollfd event = {fd, POLLIN, 0};
        const int ready = poll(&event, 1, 5000);
        if (ready < 0 && errno == EINTR)
            continue;
        if (ready <= 0 || !(event.revents & POLLIN))
        {
            fprintf(stderr, "Camera poll failed or timed out (ret=%d revents=%x)\n", ready, event.revents);
            break;
        }
        v4l2_buffer buffer = slot(0);
        if (control(fd, VIDIOC_DQBUF, &buffer) < 0)
        {
            if (errno == EAGAIN)
                continue;
            perror("VIDIOC_DQBUF");
            break;
        }
        if (buffer.index >= pool.count || (buffer.flags & V4L2_BUF_FLAG_ERROR) || buffer.bytesused < required || buffer.bytesused > slots[buffer.index].length)
        {
            fprintf(stderr, "Invalid frame in slot %u (bytesused=%u flags=%x)\n", buffer.index, buffer.bytesused, buffer.flags);
            break;
        }
        // DQBUF transfers a complete frame. Do not give the allocation back to
        // the driver until the GPU read has finished and ownership is released.
        Import& current = slots[buffer.index];
        if (convert(vkdev, opt, pipe, current.image, buffer) != 0)
            break;
        buffer = slot(buffer.index);
        if (control(fd, VIDIOC_QBUF, &buffer) < 0)
        {
            perror("VIDIOC_QBUF");
            break;
        }
        if (current.frames++ > 0)
            reused++;
        completed++;
    }
    if (control(fd, VIDIOC_STREAMOFF, &type) < 0)
        return failure("VIDIOC_STREAMOFF");
    fprintf(stderr, "Completed %d/%d frames across %u imports, %u reused\n", completed, frames, pool.count, reused);
    return completed == frames ? 0 : 1;
}

static int number(const char* s, int minimum, int maximum)
{
    char* end;
    const long n = strtol(s, &end, 10);
    return end != s && !*end && n >= minimum && n <= maximum ? (int)n : -1;
}

} // namespace

int main(int argc, char** argv)
{
    const char* format = argc > 2 ? argv[2] : "yuyv";
    const int width = argc > 3 ? number(argv[3], 1, 65535) : 640;
    const int height = argc > 4 ? number(argv[4], 1, 65535) : 480;
    const int frames = argc > 5 ? number(argv[5], 1, 1000000) : 30;
    const int gpu = argc > 6 ? number(argv[6], 0, 255) : -1;
    if (argc < 2 || argc == 4 || argc > 7 || argv[1][0] == '-' || (strcmp(format, "nv12") && strcmp(format, "yuyv")) || width < 1 || height < 1 || frames < 1 || (argc > 6 && gpu < 0))
    {
        fprintf(stderr, "Usage: %s DEVICE [yuyv|nv12 [WIDTH HEIGHT [FRAMES [GPU_INDEX]]]]\n", argv[0]);
        return 2;
    }
    if (ncnn::create_gpu_instance() != 0)
        return 1;
    const int index = gpu < 0 ? ncnn::get_default_gpu_index() : gpu;
    const ncnn::VulkanDevice* vkdev = index >= 0 && index < ncnn::get_gpu_count() ? ncnn::get_gpu_device(index) : 0;
    int result = 1;
    if (vkdev && vkdev->is_valid())
    {
        fprintf(stderr, "GPU %d %s fd=%d dma_buf=%d foreign=%d push_descriptor=%d\n", index, vkdev->info.device_name(),
                vkdev->info.support_VK_KHR_external_memory_fd(), vkdev->info.support_VK_EXT_external_memory_dma_buf(),
                vkdev->info.support_VK_EXT_queue_family_foreign(), vkdev->info.support_VK_KHR_push_descriptor());
        if (!ncnn::VkDmaBufImage::supported(vkdev))
        {
            fprintf(stderr, "GPU cannot import foreign linear DMA-BUF storage buffers\n");
            ncnn::destroy_gpu_instance();
            return 1;
        }
        const int fd = open(argv[1], O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0)
            perror(argv[1]);
        else
        {
            ncnn::VkBlobAllocator blob(vkdev);
            ncnn::VkStagingAllocator staging(vkdev);
            ncnn::Option opt;
            opt.use_vulkan_compute = true;
            opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = false;
            opt.use_packing_layout = false;
            opt.blob_vkallocator = opt.workspace_vkallocator = &blob;
            opt.staging_vkallocator = &staging;
            result = capture(fd, vkdev, opt, !strcmp(format, "nv12") ? V4L2_PIX_FMT_NV12 : V4L2_PIX_FMT_YUYV, width, height, frames);
            close(fd);
        }
    }
    else
    {
        fprintf(stderr, "No usable Vulkan device at GPU index %d\n", index);
    }
    ncnn::destroy_gpu_instance();
    return result;
}
