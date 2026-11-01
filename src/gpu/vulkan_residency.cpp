#include "moefs/gpu/vulkan_residency.hpp"

namespace moefs { namespace gpu {

bool VulkanResidencyManager::Init(VkDevice device, VkPhysicalDevice phys) {
    device_ = device;
    phys_ = phys;
    return device_ != VK_NULL_HANDLE;
}

std::optional<GpuAllocation> VulkanResidencyManager::Allocate(uint64_t size, uint32_t memory_type) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(device_, &bci, nullptr, &buf) != VK_SUCCESS) return std::nullopt;

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(device_, buf, &mr);

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = memory_type;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(device_, &mai, nullptr, &mem) != VK_SUCCESS) {
        vkDestroyBuffer(device_, buf, nullptr);
        return std::nullopt;
    }
    if (vkBindBufferMemory(device_, buf, mem, 0) != VK_SUCCESS) {
        vkFreeMemory(device_, mem, nullptr);
        vkDestroyBuffer(device_, buf, nullptr);
        return std::nullopt;
    }

    GpuAllocation a;
    a.allocation_id = next_id_++;
    a.buffer = buf;
    a.memory = mem;
    a.offset = 0;
    a.size = size;
    allocs_.push_back(a);
    resident_bytes_ += size;
    return a;
}

bool VulkanResidencyManager::Free(uint64_t allocation_id) {
    for (size_t i = 0; i < allocs_.size(); i++) {
        if (allocs_[i].allocation_id == allocation_id) {
            vkDestroyBuffer(device_, allocs_[i].buffer, nullptr);
            vkFreeMemory(device_, allocs_[i].memory, nullptr);
            resident_bytes_ -= allocs_[i].size;
            allocs_.erase(allocs_.begin() + i);
            return true;
        }
    }
    return false;
}

ResidencyStats VulkanResidencyManager::GetStats() const {
    ResidencyStats s;
    s.resident_bytes = resident_bytes_;
    s.allocation_count = allocs_.size();
    return s;
}

void VulkanResidencyManager::Shutdown() {
    for (auto& a : allocs_) {
        vkDestroyBuffer(device_, a.buffer, nullptr);
        vkFreeMemory(device_, a.memory, nullptr);
    }
    allocs_.clear();
    resident_bytes_ = 0;
    device_ = VK_NULL_HANDLE;
}

} } // namespaces