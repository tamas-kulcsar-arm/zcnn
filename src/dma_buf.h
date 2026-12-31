// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DMA_BUF_H
#define NCNN_DMA_BUF_H

#include "platform.h"

#if NCNN_LINUX_DMABUF
#include "pipeline.h"
#include <memory>

namespace ncnn {

/** A logical image plane. Offsets and strides are in bytes from the start of the DMA-BUF.
 *  Use the same borrowed fd for planes that share the same allocation. */
struct NCNN_EXPORT DmaBufPlane
{
    DmaBufPlane() : fd(-1), offset(0), stride(0)
    {
    }
    int fd;
    size_t offset;
    size_t stride;
};

/** A linear, progressive 8-bit image. RGB names specify byte order in memory.
 *  Set modifier to 0 only for known linear storage. Other modifiers are unsupported. */
struct NCNN_EXPORT DmaBufImageInfo
{
    enum Format
    {
        GRAY = 1,
        RGB,
        BGR,
        RGBA,
        BGRA,
        NV12,
        I420,
        YUY2
    };
    enum Matrix
    {
        BT601 = 0,
        BT709,
        BT2020
    };

    DmaBufImageInfo();
    int width;
    int height;
    int format;
    uint64_t modifier;
    int matrix;
    bool full_range;
    DmaBufPlane planes[3];

    /** Check dimensions, strides and 32-bit shader addressing without accessing the fds. */
    int validate() const;
};

/** Map a crop to a rectangle in the output, filling the surrounding letterbox with pad.
 *  Zero extents select the rest of the source crop or output from the corresponding origin.
 *  The output size defaults to the crop size. Normalization uses (value - mean) * norm
 *  in output channel order, including padding. Pixel values are in [0,255]. */
struct NCNN_EXPORT DmaBufTransform
{
    enum Output
    {
        RGB = 1,
        BGR,
        GRAY
    };

    DmaBufTransform();
    int crop_x, crop_y, crop_width, crop_height;
    int width, height;
    int left, top, content_width, content_height;
    int output_type;
    bool bilinear;
    float pad;
    float mean[3];
    float norm[3];

    /** Zero keeps floating-point output. One positive multiplier selects per-tensor
     *  signed INT8. Three select per-channel INT8 for RGB/BGR in output order.
     *  ncnn uses a fixed zero point of 0 and clamps rounded values to [-127, 127].
     *  Use the first layer's calibrated input multiplier for a stock convolution. */
    int int8_scale_count;
    float int8_scale[3]; ///< Multipliers applied after (pixel - mean) * norm.

    /** Validate the crop, output, letterbox and normalization for the given source. */
    int validate(const DmaBufImageInfo& image) const;
};

class VkDmaBufImagePrivate;

/** Read-only Vulkan import. Cache one per stable pool slot and allocation generation.
 *  Copies share the Vulkan import. The device must outlive the image and all commands.
 *  Keeping memory alive does not stop a producer from reusing a capture slot. */
class NCNN_EXPORT VkDmaBufImage
{
public:
    explicit VkDmaBufImage(const VulkanDevice* vkdev);

    /** Check device support for foreign linear storage buffers. Individual fds can still fail. */
    static bool supported(const VulkanDevice* vkdev);

    /** Import each allocation once. The caller retains its fds and may close them after success.
     *  Returns zero on success. A failed replacement leaves the previous import intact. */
    int create(const DmaBufImageInfo& image);

private:
    friend class VkCompute;
    friend class ImportDmaBufPipeline;
    const VulkanDevice* vkdev;
    std::shared_ptr<VkDmaBufImagePrivate> d;
};

/** One Vulkan dispatch for decoding, crop, resize, letterbox, normalization and CHW layout.
 *  Output is pack1 FP32 or FP16 according to opt.use_fp16_storage. An explicit
 *  transform.int8_scale_count selects pack1 signed INT8 instead.
 *  Reuse one pipeline for frames with the same transform and output precision. */
class NCNN_EXPORT ImportDmaBufPipeline : private Pipeline
{
public:
    explicit ImportDmaBufPipeline(const VulkanDevice* vkdev);

    /** Build the conversion shader. Use the same device and precision as the network. */
    int create(const DmaBufTransform& transform, const Option& opt);

private:
    friend class VkCompute;
    int prepare(const VkDmaBufImage& image, const Option& opt, std::vector<VkMat>& bindings, std::vector<vk_constant_type>& constants) const;
    DmaBufTransform transform;
    bool fp16;
    bool packed_int8;
    bool ready;
};

} // namespace ncnn
#endif // NCNN_LINUX_DMABUF

#endif // NCNN_DMA_BUF_H
