// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_TEST_DMA_BUF_INT8_CONV_H
#define NCNN_TEST_DMA_BUF_INT8_CONV_H

#include "command.h"
#include "datareader.h"
#include "net.h"
#include <stdint.h>
#include <stdio.h>

/** Compare fused INT8 input with the first Vulkan convolution's own quantization. */
static int check_int8_conv(const ncnn::VulkanDevice* dev, const ncnn::Option& opt, const ncnn::VkMat& f32, const ncnn::VkMat& i8)
{
    // A 1x1 identity convolution. The model stores nine signed weights padded
    // to four bytes, unit weight scales, and one input multiplier of 2.
    const char* graph = "7767517\n2 2\nInput input 0 1 in\nConvolution conv 1 1 in out 0=3 1=1 6=9 8=2\n";
    alignas(4) static const unsigned char model[] = {
        0x38, 0x4b, 0x0d, 0,
        1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63,
        0, 0, 0, 64};
    const unsigned char* ptr = model;
    ncnn::DataReaderFromMemory weights(ptr, sizeof(model));
    ncnn::Net net;
    net.opt = opt;
    net.opt.use_int8_inference = true;
    net.opt.use_cooperative_matrix = false;
    net.set_vulkan_device(dev);
    if (net.load_param_mem(graph) || net.load_model(weights) || !net.opt.use_vulkan_compute || net.layers().size() != 2 || !net.layers()[1]->support_vulkan)
    {
        fprintf(stderr, "Cannot load Vulkan INT8 convolution graph\n");
        return 1;
    }

    ncnn::Mat out[2], codes;
    uint64_t groups[2];
    for (int pass = 0; pass < 2; pass++)
    {
        const ncnn::VkMat& input = pass ? i8 : f32;
        if (input.empty() || input.dims != 3 || input.w != f32.w || input.h != f32.h || input.c != 3 || input.elempack != 1 || input.elemsize != (pass ? 1u : 4u))
            return 1;
        ncnn::VkCompute cmd(dev);
        ncnn::Extractor ex = net.create_extractor();
        ncnn::VkMat result;
        if (ex.input("in", input) || ex.extract("out", result, cmd) || result.empty())
            return 1;
        // Count only the graph work. The FP32 pass adds a Quantize dispatch.
        groups[pass] = cmd.pending_dispatch_total();
        cmd.record_clone(result, out[pass], net.opt);
        if (pass) cmd.record_clone(i8, codes, net.opt);
        if (cmd.submit_and_wait() || out[pass].empty() || out[pass].w != f32.w || out[pass].h != f32.h || out[pass].c != 3 || out[pass].elemsize != 4u)
            return 1;
    }
    if (codes.empty() || !groups[1] || groups[1] >= groups[0])
    {
        fprintf(stderr, "Expected fewer workgroups for direct INT8 input, got %llu vs %llu\n", (unsigned long long)groups[1], (unsigned long long)groups[0]);
        return 1;
    }
    for (int c = 0; c < 3; c++)
    {
        const signed char* q = codes.channel(c);
        const float* reference = out[0].channel(c);
        const float* direct = out[1].channel(c);
        for (int i = 0; i < f32.w * f32.h; i++)
        {
            if (direct[i] != reference[i] || direct[i] != q[i] * 0.5f)
            {
                fprintf(stderr, "INT8 convolution channel=%d index=%d code=%d reference=%g direct=%g\n", c, i, q[i], reference[i], direct[i]);
                return 1;
            }
        }
    }
    fprintf(stderr, "PASS Vulkan INT8 convolution, %llu -> %llu workgroups with fused input\n", (unsigned long long)groups[0], (unsigned long long)groups[1]);
    return 0;
}

#endif // NCNN_TEST_DMA_BUF_INT8_CONV_H
