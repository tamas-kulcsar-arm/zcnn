// SPDX-License-Identifier: BSD-3-Clause
// Isolate shader math from external memory support. Only this fixture uploads pixels.
#include "command.h"
#include "datareader.h"
#include "dma_buf.h"
#include "layer_shader_type.h"
#include "net.h"
#include "option.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int run(const ncnn::VulkanDevice* dev, bool fp16, bool relu)
{
    ncnn::VkBlobAllocator blob(dev);
    ncnn::VkStagingAllocator staging(dev);
    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.vulkan_device_index = dev->info.device_index();
    opt.blob_vkallocator = opt.workspace_vkallocator = &blob;
    opt.staging_vkallocator = &staging;
    opt.use_fp16_storage = fp16;
    opt.use_fp16_packed = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
    opt.use_subgroup_ops = opt.use_cooperative_matrix = false;
    opt.use_packing_layout = false;

    ncnn::Net net;
    if (relu)
    {
        net.opt = opt;
        net.set_vulkan_device(dev);
        const char* graph = "7767517\n2 2\nInput input 0 1 in\nReLU relu 1 1 in out\n";
        ncnn::DataReader weights;
        if (net.load_param_mem(graph) || net.load_model(weights) || !net.opt.use_vulkan_compute || net.layers().size() != 2 || !net.layers()[1]->support_vulkan)
        {
            fprintf(stderr, "Cannot load Vulkan ReLU graph\n");
            return 1;
        }
    }

    ncnn::Pipeline pipeline(dev);
    pipeline.set_optimal_local_size_xyz(8, 8, 1);
    if (pipeline.create(ncnn::LayerShaderType::convert_dma_buf, opt, std::vector<ncnn::vk_specialization_type>()) || pipeline.shader_info().binding_count != 4 || pipeline.shader_info().push_constant_count != 25)
    {
        fprintf(stderr, "Failed to compile or reflect the conversion shader\n");
        return 1;
    }

    typedef ncnn::DmaBufImageInfo Image;
    for (int format = Image::GRAY; format <= Image::YUY2; format++)
    {
        // A 4x2 image with misaligned plane starts and non-neutral chroma.
        ncnn::Mat fixture(20);
        unsigned char* bytes = (unsigned char*)fixture.data;
        memset(bytes, 128, 80);
        const bool color = format >= Image::RGB && format <= Image::BGRA;
        for (int y = 0; y < 2; y++)
            for (int x = 0; x < 4; x++)
            {
                unsigned char* row = bytes + 1 + y * 19;
                unsigned char v = (unsigned char)(32 + 20 * x + 4 * y);
                if (color)
                {
                    unsigned char* pixel = row + x * (format >= Image::RGBA ? 4 : 3);
                    int r = format == Image::RGB || format == Image::RGBA ? 0 : 2;
                    pixel[r] = v + 10;
                    pixel[1] = v;
                    pixel[2 - r] = v - 10;
                }
                else
                    row[x * (format == Image::YUY2 ? 2 : 1)] = v;
            }

        if (format == Image::NV12 || format == Image::I420)
            for (int i = 0; i < 2; i++)
            {
                bytes[49 + i * (format == Image::NV12 ? 2 : 1)] = 133;
                bytes[format == Image::NV12 ? 50 + 2 * i : 63 + i] = 118;
            }
        if (format == Image::YUY2)
            for (int i = 0; i < 4; i++)
            {
                int base = 1 + (i / 2) * 19 + (i % 2) * 4;
                bytes[base + 1] = 133;
                bytes[base + 3] = 118;
            }

        ncnn::VkCompute cmd(dev);
        ncnn::VkMat src;
        cmd.record_clone(fixture, src, opt);
        ncnn::VkMat dst(5, 3, 3, fp16 ? 2u : 4u, 1, &blob);
        if (src.empty() || dst.empty())
            return 1;

        // Crop x=[1,3), bilinearly resize to 3x1, center on a 5x3 BGR canvas.
        std::vector<ncnn::vk_constant_type> constants(25);
        const unsigned int layout[] = {(unsigned int)format | 64u | (2u << 7) | 512u, 1, 19, 49, 7, 63, 5, 1, 0, 2, 2, 5, 3, (unsigned int)dst.cstep, 1, 1, 3, 1};
        for (int i = 0; i < 18; i++)
            constants[i].u32 = layout[i];
        constants[18].f = 114.f;
        for (int c = 0; c < 3; c++)
        {
            constants[19 + c].f = 50.f + c;
            constants[22 + c].f = 0.5f * (c + 1);
        }

        std::vector<ncnn::VkMat> bindings(3, src);
        bindings.push_back(dst);
        cmd.record_pipeline(&pipeline, bindings, std::vector<ncnn::VkImageMat>(), constants, ncnn::Mat(5, 3, (void*)0));
        ncnn::Mat output;
        if (relu)
        {
            // Same graph and handoff as the Linux heap probe, even on a GPU
            // without external-memory support. No intermediate readback.
            ncnn::Extractor ex = net.create_extractor();
            if (ex.input("in", dst)) return 1;
            bindings.clear();
            dst.release();
            ncnn::VkMat result;
            if (ex.extract("out", result, cmd) || result.empty()) return 1;
            cmd.record_download(result, output, net.opt);
            if (cmd.submit_and_wait()) return 1;
        }
        else
        {
            cmd.record_clone(dst, output, opt);
            if (cmd.submit_and_wait()) return 1;
        }
        if (output.empty() || output.w != 5 || output.h != 3 || output.c != 3 || output.elemsize != (fp16 ? 2u : 4u))
            return 1;
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < 15; i++)
            {
                const float yuv_to_bgr[] = {1.772f * 5, -0.344136f * 5 + 0.714136f * 10, -1.402f * 10};
                float delta = color ? (c - 1) * 10.f : format == Image::GRAY ? 0.f
                                                                             : yuv_to_bgr[c];
                float pixel = i >= 6 && i <= 8 ? 54.f + (i - 6) * 10 + delta : 114.f;
                float expected = (pixel - 50 - c) * (c + 1) * 0.5f;
                if (relu && expected < 0.f) expected = 0.f;
                const ncnn::Mat channel = output.channel(c);
                float actual = fp16 ? ncnn::float16_to_float32(((const unsigned short*)channel.data)[i]) : channel[i];
                if (!(fabsf(actual - expected) < (fp16 ? 0.03f : 0.0002f)))
                {
                    fprintf(stderr, "format=%d fp16=%d channel=%d index=%d expected=%g got=%g\n", format, fp16, c, i, expected, actual);
                    return 1;
                }
            }
    }
    fprintf(stderr, "PASS eight input formats, crop, bilinear, padding, BGR and normalization in fp%d%s\n", fp16 ? 16 : 32, relu ? " -> Vulkan ReLU" : "");
    return 0;
}

int main()
{
    const ncnn::VulkanDevice* dev = ncnn::get_gpu_device();
    if (!dev || !dev->is_valid())
        return 77;
    int result = run(dev, false, false);
    if (!result && dev->info.support_fp16_storage())
        result = run(dev, true, false);
    if (!result)
        result = run(dev, false, true);
    ncnn::destroy_gpu_instance();
    return result;
}
