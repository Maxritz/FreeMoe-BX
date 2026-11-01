/**
 * @file vulkan_residency.hpp
 * @brief Vulkan VRAM residency manager: allocate, upload, find, evict.
 */
#pragma once
#include <cstdint>
#include <cstddef>
#include <optional>
#include <vector>
#include <vulkan/vulkan.h>

namespace moefs { namespace gpu {

struct GpuAllocation {
    uint64_t allocation_id = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

struct ResidencyStats { uint64_t resident_bytes = 0; uint64_t allocation_count = 0; };

class IVramResidencyManager {
public:
    virtual ~IVramResidencyManager() = default;
    virtual bool Init(VkDevice device, VkPhysicalDevice phys) = 0;
    virtual std::optional<GpuAllocation> Allocate(uint64_t size, uint32_t memory_type) = 0;
    virtual bool Free(uint64_t allocation_id) = 0;
    virtual ResidencyStats GetStats() const = 0;
    virtual void Shutdown() = 0;
};

// Minimal implementation using vkCreateBuffer + vkAllocateMemory
class VulkanResidencyManager : public IVramResidencyManager {
public:
    bool Init(VkDevice device, VkPhysicalDevice phys) override;
    std::optional<GpuAllocation> Allocate(uint64_t size, uint32_t memory_type) override;
    bool Free(uint64_t allocation_id) override;
    ResidencyStats GetStats() const override;
    void Shutdown() override;
private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    std::vector<GpuAllocation> allocs_;
    uint64_t next_id_ = 1;
    uint64_t resident_bytes_ = 0;
};

} } // namespaces