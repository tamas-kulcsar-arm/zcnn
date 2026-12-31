// SPDX-License-Identifier: BSD-3-Clause
// Private shader configuration shared by the FD importer and ordinary-buffer probe.

#ifndef NCNN_DMA_BUF_SHADER_H
#define NCNN_DMA_BUF_SHADER_H

#include "dma_buf.h"
#include "layer_shader_type.h"
#include "option.h"
#include <string.h>

namespace ncnn {
namespace dma_buf_detail {

// ncnn may be compiled with -ffast-math, including finite-math-only.
inline bool finite_value(float v)
{
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

inline bool valid_scales(const DmaBufTransform& t)
{
    if (t.int8_scale_count == 0) return true;
#if NCNN_INT8
    if (t.int8_scale_count != 1 && !(t.int8_scale_count == 3 && (t.output_type == DmaBufTransform::RGB || t.output_type == DmaBufTransform::BGR)))
        return false;
    for (int i = 0; i < t.int8_scale_count; i++)
        if (!finite_value(t.int8_scale[i]) || t.int8_scale[i] <= 0.f)
            return false;
    return true;
#else
    return false;
#endif
}

inline int create_shader(Pipeline& pipeline, const DmaBufTransform& t, const Option& opt, bool& packed_int8)
{
    const bool quantize = t.int8_scale_count != 0;
    const GpuInfo& info = pipeline.vkdev->info;
    if (!valid_scales(t) || (!quantize && ((opt.use_fp16_storage && !info.support_fp16_storage()) || opt.use_bf16_storage || opt.use_bf16_packed)))
    {
        NCNN_LOGE("invalid dma-buf quantization or unsupported floating-point storage");
        return -1;
    }

    // The network may enable several precisions simultaneously. Select exactly
    // one output storage type for this shader and keep the math in FP32.
    Option shader = opt;
    shader.vulkan_device_index = info.device_index();
    shader.use_bf16_storage = shader.use_bf16_packed = false;
    shader.use_fp16_storage = !quantize && opt.use_fp16_storage;
    shader.use_fp16_packed = shader.use_fp16_arithmetic = shader.use_fp16_uniform = false;
    shader.use_int8_storage = quantize && opt.use_int8_storage && info.support_int8_storage();
    shader.use_int8_packed = quantize && !shader.use_int8_storage;
    shader.use_int8_arithmetic = shader.use_int8_uniform = false;
    shader.use_subgroup_ops = shader.use_cooperative_matrix = false;

    // Scales are constant for the pipeline. Specialization keeps the existing
    // 25 push constants within Vulkan's minimum push constant limit.
    std::vector<vk_specialization_type> scales(quantize ? 3 : 0);
    if (quantize)
        for (int i = 0; i < 3; i++)
            scales[i].f = t.int8_scale[t.int8_scale_count == 1 ? 0 : i];

    pipeline.set_optimal_local_size_xyz(8, 8, 1);
    if (pipeline.create(LayerShaderType::convert_dma_buf, shader, scales) != 0)
        return -1;
    if (pipeline.shader_info().binding_count != 4 || pipeline.shader_info().push_constant_count != 25)
    {
        NCNN_LOGE("unexpected dma-buf shader interface");
        return -1;
    }
    packed_int8 = shader.use_int8_packed;
    return 0;
}

} // namespace dma_buf_detail
} // namespace ncnn
#endif // NCNN_DMA_BUF_SHADER_H
