// SPDX-License-Identifier: BSD-3-Clause

#include "dma_buf.h"

#if NCNN_LINUX_DMABUF

#include "layer_shader_type.h"
#include "option.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ncnn {

DmaBufImageInfo::DmaBufImageInfo()
    : width(0), height(0), format(0), modifier(UINT64_MAX), matrix(BT601), full_range(true)
{
}

DmaBufTransform::DmaBufTransform()
    : crop_x(0), crop_y(0), crop_width(0), crop_height(0), width(0), height(0), left(0), top(0), content_width(0), content_height(0), output_type(RGB), bilinear(true), pad(0.f)
{
    for (int i = 0; i < 3; i++)
    {
        mean[i] = 0.f;
        norm[i] = 1.f;
    }
}

namespace {

// Resolve the last active byte of each plane independently. The VkMat wrapper
// aligns even a one-dimensional binding to 16 bytes. Never assume that the
// driver allocated this padding: verify the actual fd size before binding.
static int plane_ranges(const DmaBufImageInfo& image, size_t ranges[3])
{
    typedef DmaBufImageInfo Image;
    if (image.modifier != 0 || image.width <= 0 || image.width > 65535 || image.height <= 0 || image.height > 65535 || image.matrix < Image::BT601 || image.matrix > Image::BT2020)
        return -1;

    const int w = image.width;
    const int h = image.height;
    int rows[3] = {h, 0, 0};
    int bytes[3] = {w, 0, 0};
    switch (image.format)
    {
    case Image::GRAY: break;
    case Image::RGB:
    case Image::BGR: bytes[0] = w * 3; break;
    case Image::RGBA:
    case Image::BGRA: bytes[0] = w * 4; break;
    case Image::NV12:
        rows[1] = (h + 1) / 2;
        bytes[1] = ((w + 1) / 2) * 2;
        break;
    case Image::I420:
        rows[1] = rows[2] = (h + 1) / 2;
        bytes[1] = bytes[2] = (w + 1) / 2;
        break;
    case Image::YUY2:
        if (w % 2 != 0)
            return -1;
        bytes[0] = w * 2;
        break;
    default:
        return -1;
    }

    int count = 0;
    for (; count < 3 && rows[count]; count++)
    {
        const DmaBufPlane& plane = image.planes[count];
        if (plane.fd < 0 || plane.offset > UINT32_MAX || plane.stride > UINT32_MAX || plane.stride < (size_t)bytes[count])
            return -1;
        const uint64_t end = plane.offset + (uint64_t)(rows[count] - 1) * plane.stride + bytes[count];
        if (end > UINT32_MAX - 15u)
            return -1;
        ranges[count] = alignSize((size_t)end, 16);
    }
    return count;
}

// ncnn may be compiled with -ffast-math, including finite-math-only.
static bool finite_value(float v)
{
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static int resolve_transform(const DmaBufImageInfo& image, DmaBufTransform& t)
{
    // Bounded extents also keep the nearest-neighbour coordinate products in uint32.
    if (t.crop_x < 0 || t.crop_x >= image.width || t.crop_y < 0 || t.crop_y >= image.height)
        return -1;
    if (!t.crop_width) t.crop_width = image.width - t.crop_x;
    if (!t.crop_height) t.crop_height = image.height - t.crop_y;
    if (t.crop_width < 1 || t.crop_width > image.width - t.crop_x || t.crop_height < 1 || t.crop_height > image.height - t.crop_y)
        return -1;
    if (!t.width) t.width = t.crop_width;
    if (!t.height) t.height = t.crop_height;
    if (t.width < 1 || t.width > 65535 || t.height < 1 || t.height > 65535 || t.left < 0 || t.left >= t.width || t.top < 0 || t.top >= t.height)
        return -1;
    if (!t.content_width) t.content_width = t.width - t.left;
    if (!t.content_height) t.content_height = t.height - t.top;
    if (t.content_width < 1 || t.content_width > t.width - t.left || t.content_height < 1 || t.content_height > t.height - t.top)
        return -1;
    if (t.output_type < DmaBufTransform::RGB || t.output_type > DmaBufTransform::GRAY || !finite_value(t.pad) || t.pad < 0.f || t.pad > 255.f)
        return -1;
    for (int i = 0; i < 3; i++)
        if (!finite_value(t.mean[i]) || !finite_value(t.norm[i]))
            return -1;
    return 0;
}

static const VkExternalMemoryHandleTypeFlagBits handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

static VkExternalMemoryFeatureFlags import_features(const VulkanDevice* vkdev)
{
    if (!vkdev || !vkdev->is_valid() || !vkdev->info.support_VK_EXT_external_memory_dma_buf() || !vkdev->info.support_VK_EXT_queue_family_foreign() || !vkdev->vkGetMemoryFdPropertiesKHR || !vkdev->vkGetBufferMemoryRequirements2KHR || !vkGetPhysicalDeviceExternalBufferPropertiesKHR)
        return 0;

    VkPhysicalDeviceExternalBufferInfoKHR query = {};
    query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO_KHR;
    query.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    query.handleType = handle_type;
    VkExternalBufferPropertiesKHR properties = {};
    properties.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES_KHR;
    vkGetPhysicalDeviceExternalBufferPropertiesKHR(vkdev->info.physicalDevice(), &query, &properties);
    if (!(properties.externalMemoryProperties.compatibleHandleTypes & handle_type))
        return 0;
    return properties.externalMemoryProperties.externalMemoryFeatures;
}

} // namespace

int DmaBufImageInfo::validate() const
{
    size_t ranges[3];
    return plane_ranges(*this, ranges) > 0 ? 0 : -1;
}

int DmaBufTransform::validate(const DmaBufImageInfo& image) const
{
    DmaBufTransform t = *this;
    return image.validate() == 0 ? resolve_transform(image, t) : -1;
}

class VkDmaBufImagePrivate
{
public:
    explicit VkDmaBufImagePrivate(const VulkanDevice* dev, const DmaBufImageInfo& info)
        : vkdev(dev), image(info), buffers(), plane_buffer()
    {
    }

    ~VkDmaBufImagePrivate()
    {
        for (int i = 0; i < 3; i++)
        {
            if (buffers[i].buffer)
                vkDestroyBuffer(vkdev->vkdevice(), buffers[i].buffer, 0);
            if (buffers[i].memory)
                vkFreeMemory(vkdev->vkdevice(), buffers[i].memory, 0);
        }
    }

    int import_buffer(int fd, VkBufferMemory& b, bool dedicated_only)
    {
        const VkDevice device = vkdev->vkdevice();
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0 || (uint64_t)st.st_size < b.capacity || b.capacity > vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange || (vkdev->info.max_buffer_size() && b.capacity > vkdev->info.max_buffer_size()))
        {
            NCNN_LOGE("dma-buf fd %d has invalid allocation size or exceeds storage buffer range (need %zu bytes)", fd, b.capacity);
            return -1;
        }

        VkMemoryFdPropertiesKHR props = {};
        props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
        VkResult ret = vkdev->vkGetMemoryFdPropertiesKHR(device, handle_type, fd, &props);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkGetMemoryFdPropertiesKHR failed for dma-buf fd %d: %d", fd, ret);
            return -1;
        }

        VkExternalMemoryBufferCreateInfoKHR external = {};
        external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO_KHR;
        external.handleTypes = handle_type;
        VkBufferCreateInfo buffer_info = {};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.pNext = &external;
        buffer_info.size = b.capacity;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buffer;
        ret = vkCreateBuffer(device, &buffer_info, 0, &buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateBuffer for dma-buf failed %d", ret);
            return -1;
        }
        b.buffer = buffer;

        VkBufferMemoryRequirementsInfo2KHR query = {};
        query.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2_KHR;
        query.buffer = b.buffer;
        VkMemoryDedicatedRequirementsKHR dedicated = {};
        dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS_KHR;
        VkMemoryRequirements2KHR requirements = {};
        requirements.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2_KHR;
        requirements.pNext = &dedicated;
        vkdev->vkGetBufferMemoryRequirements2KHR(device, &query, &requirements);

        const uint32_t bits = props.memoryTypeBits & requirements.memoryRequirements.memoryTypeBits;
        if (!bits || requirements.memoryRequirements.size > (uint64_t)st.st_size)
        {
            NCNN_LOGE("dma-buf incompatible: fd bits %x, buffer bits %x, allocation %llu, required %llu",
                      props.memoryTypeBits, requirements.memoryRequirements.memoryTypeBits, (unsigned long long)st.st_size, (unsigned long long)requirements.memoryRequirements.size);
            return -1;
        }
        b.memory_type_index = vkdev->find_memory_index(bits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (b.memory_type_index >= vkdev->info.physicalDeviceMemoryProperties().memoryTypeCount)
            return -1;

        VkMemoryDedicatedAllocateInfoKHR dedicated_info = {};
        dedicated_info.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO_KHR;
        dedicated_info.buffer = b.buffer;
        VkImportMemoryFdInfoKHR import_info = {};
        import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        import_info.handleType = handle_type;
        if (dedicated_only || dedicated.requiresDedicatedAllocation)
            import_info.pNext = &dedicated_info;

        VkMemoryAllocateInfo allocation = {};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.pNext = &import_info;
        allocation.memoryTypeIndex = b.memory_type_index;
        allocation.allocationSize = requirements.memoryRequirements.size;

        // Only a successful vkAllocateMemory transfers ownership of the duplicate.
        do
        {
            import_info.fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
        } while (import_info.fd < 0 && errno == EINTR);
        if (import_info.fd < 0)
        {
            NCNN_LOGE("cannot duplicate dma-buf fd %d: errno %d", fd, errno);
            return -1;
        }
        VkDeviceMemory memory;
        ret = vkAllocateMemory(device, &allocation, 0, &memory);
        if (ret != VK_SUCCESS)
        {
            close(import_info.fd);
            NCNN_LOGE("vkAllocateMemory for dma-buf failed %d", ret);
            return -1;
        }
        b.memory = memory;
        ret = vkBindBufferMemory(device, b.buffer, b.memory, 0);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkBindBufferMemory for dma-buf failed %d", ret);
            return -1;
        }
        // Ownership is handled explicitly around the read-only shader. These bindings
        // never enter a network or the weight-upload path.
        b.stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        b.access_flags = VK_ACCESS_SHADER_READ_BIT;
        return 0;
    }

    const VulkanDevice* vkdev;
    DmaBufImageInfo image;
    VkBufferMemory buffers[3];
    int plane_buffer[3];
};

VkDmaBufImage::VkDmaBufImage(const VulkanDevice* dev) : vkdev(dev)
{
}

bool VkDmaBufImage::supported(const VulkanDevice* dev)
{
    return (import_features(dev) & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
}

int VkDmaBufImage::create(const DmaBufImageInfo& info)
{
    size_t ranges[3];
    const int count = plane_ranges(info, ranges);
    if (count < 0)
    {
        NCNN_LOGE("invalid dma-buf image, expected an explicitly linear layout with valid pitches");
        return -1;
    }
    const VkExternalMemoryFeatureFlags features = import_features(vkdev);
    if (!(features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT))
    {
        NCNN_LOGE("device cannot import a foreign dma-buf as a storage buffer");
        return -1;
    }

    std::shared_ptr<VkDmaBufImagePrivate> next = std::make_shared<VkDmaBufImagePrivate>(vkdev, info);
    for (int i = 0; i < count; i++)
    {
        int slot = 0;
        while (slot < i && info.planes[slot].fd != info.planes[i].fd)
            slot++;
        next->plane_buffer[i] = slot;
        next->buffers[slot].capacity = std::max(next->buffers[slot].capacity, ranges[i]);
    }
    for (int i = 0; i < count; i++)
    {
        if (next->buffers[i].capacity && next->import_buffer(info.planes[i].fd, next->buffers[i], features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0)
            return -1;
    }
    d.swap(next);
    return 0;
}

ImportDmaBufPipeline::ImportDmaBufPipeline(const VulkanDevice* dev)
    : Pipeline(dev), fp16(false), ready(false)
{
}

int ImportDmaBufPipeline::create(const DmaBufTransform& t, const Option& opt)
{
    ready = false;
    if (!VkDmaBufImage::supported(vkdev) || (opt.use_fp16_storage && !vkdev->info.support_fp16_storage()) || opt.use_bf16_storage || opt.use_bf16_packed)
    {
        NCNN_LOGE("dma-buf requires foreign storage buffers and compatible fp32 or fp16 storage");
        return -1;
    }

    // Only the final store needs the network's precision. Compute in float32.
    Option shader = opt;
    shader.vulkan_device_index = vkdev->info.device_index();
    shader.use_fp16_packed = false;
    shader.use_fp16_arithmetic = false;
    shader.use_fp16_uniform = false;
    shader.use_subgroup_ops = false;
    shader.use_cooperative_matrix = false;
    set_optimal_local_size_xyz(8, 8, 1);
    if (Pipeline::create(LayerShaderType::convert_dma_buf, shader, std::vector<vk_specialization_type>()) != 0)
        return -1;
    if (shader_info().binding_count != 4 || shader_info().push_constant_count != 25)
    {
        NCNN_LOGE("unexpected dma-buf shader interface");
        return -1;
    }
    fp16 = opt.use_fp16_storage;
    transform = t;
    ready = true;
    return 0;
}

int ImportDmaBufPipeline::prepare(const VkDmaBufImage& image, const Option& opt, std::vector<VkMat>& bindings, std::vector<vk_constant_type>& constants) const
{
    if (!ready || !image.d || image.vkdev != vkdev || !opt.blob_vkallocator || opt.blob_vkallocator->vkdev != vkdev || opt.use_fp16_storage != fp16 || opt.use_bf16_storage || opt.use_bf16_packed)
    {
        NCNN_LOGE("dma-buf import requires a matching image, pipeline, blob allocator and precision");
        return -1;
    }

    const DmaBufImageInfo& info = image.d->image;
    DmaBufTransform t = transform;
    if (resolve_transform(info, t) != 0)
    {
        NCNN_LOGE("invalid dma-buf crop, letterbox or normalization");
        return -1;
    }

    const size_t elemsize = fp16 ? 2u : 4u;
    const int channels = t.output_type == DmaBufTransform::GRAY ? 1 : 3;
    const uint64_t plane_bytes = ((uint64_t)t.width * t.height * elemsize + 15u) & ~uint64_t(15);
    if (plane_bytes * channels > vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange)
    {
        NCNN_LOGE("dma-buf output exceeds storage buffer range");
        return -1;
    }
    VkMat dst(t.width, t.height, channels, elemsize, 1, opt.blob_vkallocator);
    if (dst.empty())
        return -100;

    // Unused descriptors alias plane 0. No borrowed view escapes into the graph.
    bindings.resize(4);
    constants.resize(25);
    constants[0].u32 = info.format | (info.matrix << 4) | (info.full_range << 6) | (t.output_type << 7) | (t.bilinear << 9);
    for (int i = 0; i < 3; i++)
    {
        VkBufferMemory* b = &image.d->buffers[image.d->plane_buffer[i]];
        bindings[i] = VkMat((int)(b->capacity / 4), b, 4u, (VkAllocator*)0);
        constants[1 + 2 * i].u32 = (uint32_t)info.planes[i].offset;
        constants[2 + 2 * i].u32 = (uint32_t)info.planes[i].stride;
    }
    bindings[3] = dst;
    constants[7].u32 = t.crop_x;
    constants[8].u32 = t.crop_y;
    constants[9].u32 = t.crop_width;
    constants[10].u32 = t.crop_height;
    constants[11].u32 = t.width;
    constants[12].u32 = t.height;
    constants[13].u32 = (uint32_t)dst.cstep;
    constants[14].u32 = t.left;
    constants[15].u32 = t.top;
    constants[16].u32 = t.content_width;
    constants[17].u32 = t.content_height;
    constants[18].f = t.pad;
    for (int i = 0; i < 3; i++)
    {
        constants[19 + i].f = t.mean[i];
        constants[22 + i].f = t.norm[i];
    }
    return 0;
}

} // namespace ncnn
#endif // NCNN_LINUX_DMABUF
