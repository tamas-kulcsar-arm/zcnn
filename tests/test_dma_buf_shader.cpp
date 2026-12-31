// SPDX-License-Identifier: BSD-3-Clause
// Isolate shader math from external memory support. Only this fixture uploads pixels.
#include "command.h"
#include "datareader.h"
#include "dma_buf.h"
#include "dma_buf_shader.h"
#include "net.h"
#include "option.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#if NCNN_INT8
#include "dma_buf_int8_conv.h"

// Use the runtime's actual Quantize layer on FP32 reference pixels. Channel
// padding is allocator-owned and may differ between CPU and Vulkan tensors.
static int check_int8(const ncnn::VulkanDevice* dev, const ncnn::Option& opt, const ncnn::VkMat& src,
                      const ncnn::Mat& pixels, std::vector<ncnn::vk_constant_type> constants, const ncnn::VkMat* conv_input)
{
    ncnn::Option cpu;
    cpu.num_threads = 1;
    cpu.use_packing_layout = false;
    const int format = constants[0].u32 & 15;
    for (int count = 1; count <= pixels.c; count += 2)
    {
        ncnn::DmaBufTransform t;
        t.output_type = (constants[0].u32 >> 7) & 3;
        t.int8_scale_count = count;
        t.int8_scale[0] = 2.f;
        t.int8_scale[1] = 0.5f;
        t.int8_scale[2] = 3.75f;
        ncnn::Mat scales(count, t.int8_scale);
        ncnn::Mat reference;
        ncnn::quantize_to_int8(pixels, reference, scales, cpu);
        if (reference.empty() || reference.elemsize != 1 || reference.elempack != 1)
            return 1;

        // Force the packed fallback even on hardware that supports byte stores.
        for (int native = 0; native <= (int)dev->info.support_int8_storage(); native++)
        {
            ncnn::Option shader = opt;
            shader.use_int8_storage = native != 0;
            ncnn::Pipeline pipeline(dev);
            bool packed = false;
            if (ncnn::dma_buf_detail::create_shader(pipeline, t, shader, packed) || packed == (native != 0))
                return 1;
            ncnn::VkMat dst(pixels.w, pixels.h, pixels.c, 1u, 1, opt.blob_vkallocator);
            if (dst.empty()) return 1;
            constants[13].u32 = (unsigned int)dst.cstep;
            std::vector<ncnn::VkMat> bindings(3, src);
            bindings.push_back(dst);
            ncnn::VkCompute cmd(dev);
            ncnn::Mat grid(dst.w, packed ? (dst.h + 3) / 4 : dst.h, (void*)0);
            cmd.record_pipeline(&pipeline, bindings, std::vector<ncnn::VkImageMat>(), constants, grid);
            ncnn::Mat result;
            cmd.record_clone(dst, result, opt);
            if (cmd.submit_and_wait() || result.empty() || result.w != pixels.w || result.h != pixels.h || result.c != pixels.c || result.elemsize != 1)
                return 1;
            for (int c = 0; c < pixels.c; c++)
            {
                const signed char* actual = result.channel(c);
                const signed char* expected = reference.channel(c);
                for (int i = 0; i < pixels.w * pixels.h; i++)
                {
                    if (actual[i] != expected[i])
                    {
                        fprintf(stderr, "INT8 format=%d native=%d scales=%d channel=%d index=%d expected=%d got=%d\n", format, native, count, c, i, expected[i], actual[i]);
                        return 1;
                    }
                }
            }
            if (conv_input && count == 1 && native == (int)dev->info.support_int8_storage() && check_int8_conv(dev, opt, *conv_input, dst))
                return 1;
        }
    }
    return 0;
}

static int check_int8_gray(const ncnn::VulkanDevice* dev, const ncnn::Option& opt)
{
    // Both signs of half-integer ties, saturation and a partial final word.
    const unsigned char row[] = {0, 1, 125, 127, 128, 129, 131, 254, 255};
    ncnn::Mat fixture(21);
    ncnn::Mat pixels(9, 9, 1);
    memset(fixture.data, 0, 84);
    for (int i = 0; i < 81; i++)
    {
        ((unsigned char*)fixture.data)[i] = row[i % 9];
        pixels[i] = (row[i % 9] - 128.f) * 0.75f;
    }
    ncnn::VkMat src;
    ncnn::VkCompute cmd(dev);
    cmd.record_clone(fixture, src, opt);
    if (cmd.submit_and_wait() || src.empty()) return 1;
    std::vector<ncnn::vk_constant_type> constants(25);
    constants[0].u32 = ncnn::DmaBufImageInfo::GRAY | 64u | (3u << 7);
    constants[2].u32 = 9;
    constants[9].u32 = constants[10].u32 = constants[11].u32 = constants[12].u32 = 9;
    constants[16].u32 = constants[17].u32 = 9;
    constants[19].f = 128.f;
    constants[22].f = 0.75f;
    return check_int8(dev, opt, src, pixels, constants, 0);
}
#endif // NCNN_INT8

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
    bool packed = false;
    if (ncnn::dma_buf_detail::create_shader(pipeline, ncnn::DmaBufTransform(), opt, packed) || packed)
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
#if NCNN_INT8
        if (!fp16 && !relu && check_int8(dev, opt, src, output, constants, format == Image::NV12 ? &dst : 0))
            return 1;
#endif
    }
#if NCNN_INT8
    if (!fp16 && !relu)
    {
        if (check_int8_gray(dev, opt)) return 1;
        fprintf(stderr, "PASS INT8 matches ncnn Quantize byte-for-byte, eight formats, gray output, ties and saturation, packed%s stores\n", dev->info.support_int8_storage() ? " and native" : "");
    }
#endif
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
