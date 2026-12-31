// SPDX-License-Identifier: BSD-3-Clause
// Descriptor validation is deliberately independent of Vulkan and actual fds.

#include "dma_buf.h"
#include <limits>
#include <stdio.h>

#define CHECK(condition)                                                    \
    do {                                                                    \
        if (!(condition))                                                   \
        {                                                                   \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

int main()
{
    typedef ncnn::DmaBufImageInfo Image;
    CHECK(!ncnn::VkDmaBufImage::supported(0));
    Image image;
    image.width = 3;
    image.height = 3;
    image.format = Image::NV12;
    image.planes[0].fd = image.planes[1].fd = 0;
    image.planes[0].stride = 5;
    image.planes[1].stride = 4;
    image.planes[1].offset = 23;
    CHECK(image.validate() != 0); // Unknown layout.
    image.modifier = 1;
    CHECK(image.validate() != 0);
    image.modifier = 0;
    CHECK(image.validate() == 0);
    image.planes[1].stride = 3;
    CHECK(image.validate() != 0); // Odd width needs a complete final UV pair.
    image.planes[1].stride = 4;
    image.planes[1].fd = -1;
    CHECK(image.validate() != 0);
    image.planes[1].fd = 17;
    image.planes[1].offset = 0;
    CHECK(image.validate() == 0);
    image.planes[1].offset = UINT32_MAX - 4u;
    CHECK(image.validate() != 0);
    image.planes[1].offset = 0;
    image.planes[1].stride = SIZE_MAX;
    CHECK(image.validate() != 0);
    image.planes[1].stride = 2;
    image.format = Image::I420;
    CHECK(image.validate() != 0);
    image.planes[2].fd = 18;
    image.planes[2].stride = 7;
    CHECK(image.validate() == 0);

    image.format = Image::YUY2;
    image.planes[0].stride = 8;
    CHECK(image.validate() != 0);
    image.width = 4;
    CHECK(image.validate() == 0);
    image.planes[0].stride--;
    CHECK(image.validate() != 0);
    const int steps[] = {1, 3, 3, 4, 4};
    for (int i = 0; i < 5; i++)
    {
        image.format = Image::GRAY + i;
        image.planes[0].stride = image.width * steps[i];
        CHECK(image.validate() == 0);
        image.planes[0].stride--;
        CHECK(image.validate() != 0);
    }
    image.planes[0].stride = 16;
    image.format = 99;
    CHECK(image.validate() != 0);
    image.format = Image::BGRA;
    image.height = 0;
    CHECK(image.validate() != 0);
    image.height = 3;
    image.matrix = -1;
    CHECK(image.validate() != 0);
    image.matrix = Image::BT709;

    ncnn::DmaBufTransform t;
    CHECK(t.validate(image) == 0);
    t.crop_x = 1;
    t.crop_width = 4;
    CHECK(t.validate(image) != 0);
    t.crop_width = 3;
    t.width = 13;
    t.height = 10;
    t.left = 2;
    t.content_width = 10;
    CHECK(t.validate(image) == 0);
    t.top = 1;
    t.content_height = 10;
    CHECK(t.validate(image) != 0);
    t.content_height = 9;
    t.pad = 114.f;
    CHECK(t.validate(image) == 0);
    t.pad = 256.f;
    CHECK(t.validate(image) != 0);
    t.pad = 0.f;
    t.norm[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(t.validate(image) != 0);
    t.norm[0] = 1.f;
    t.mean[2] = std::numeric_limits<float>::infinity();
    CHECK(t.validate(image) != 0);
    t.mean[2] = 0.f;
    CHECK(t.int8_scale_count == 0);
    t.int8_scale_count = 1;
#if NCNN_INT8
    CHECK(t.validate(image) == 0);
    t.int8_scale_count = 3;
    t.int8_scale[2] = 0.125f;
    CHECK(t.validate(image) == 0);
    t.output_type = ncnn::DmaBufTransform::GRAY;
    CHECK(t.validate(image) != 0);
    t.int8_scale_count = 1;
    CHECK(t.validate(image) == 0);
    t.output_type = ncnn::DmaBufTransform::BGR;
    t.int8_scale_count = 3;
    t.int8_scale[2] = 0.f;
    CHECK(t.validate(image) != 0);
    t.int8_scale[2] = -1.f;
    CHECK(t.validate(image) != 0);
    t.int8_scale[2] = std::numeric_limits<float>::infinity();
    CHECK(t.validate(image) != 0);
    t.int8_scale[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(t.validate(image) != 0);
    t.int8_scale[2] = 1.f;
#else
    CHECK(t.validate(image) != 0);
#endif
    t.int8_scale_count = -1;
    CHECK(t.validate(image) != 0);
    t.int8_scale_count = 2;
    CHECK(t.validate(image) != 0);
    t.int8_scale_count = 4;
    CHECK(t.validate(image) != 0);
    return 0;
}
