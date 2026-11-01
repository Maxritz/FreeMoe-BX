#include "moefs/gpu/vulkan_residency.hpp"

namespace moefs { namespace gpu {

bool VulkanResidencyManager::Init(VkDevice device, VkPhysicalDevice phys) {
    device_ = device;
    phys_ = phys;
    return device_ != VK_NULL_HANDLE;
}

bool VulkanResidencyManager::is_lru(const Entry& a, const Entry& b) {
    return a.tick < b.tick;
}

bool VulkanResidencyManager::evict_until_fits(uint64_t incoming_size) {
    if (budget_ == 0) return true;
    while (resident_bytes_ + incoming_size > budget_) {
        if (allocs_.empty()) return false;
        if (!EvictOne().has_value()) return false;
    }
    return true;
}

std::optional<GpuAllocation> VulkanResidencyManager::Allocate(uint64_t size, uint32_t memory_type) {
    if (!evict_until_fits(size)) return std::nullopt;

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
    Entry e; e.a = a; e.tick = ++tick_;
    allocs_.push_back(e);
    resident_bytes_ += size;
    return a;
}

std::optional<GpuAllocation> VulkanResidencyManager::EvictOne() {
    if (allocs_.empty()) return std::nullopt;
    // LRU: evict the oldest-tick allocation.
    size_t victim = 0;
    for (size_t i = 1; i < allocs_.size(); i++)
        if (is_lru(allocs_[i], allocs_[victim])) victim = i;
    GpuAllocation out = allocs_[victim].a;
    vkDestroyBuffer(device_, out.buffer, nullptr);
    vkFreeMemory(device_, out.memory, nullptr);
    resident_bytes_ -= out.size;
    allocs_.erase(allocs_.begin() + (long)victim);
    evictions_++;
    return out;
}

bool VulkanResidencyManager::Free(uint64_t allocation_id) {
    for (size_t i = 0; i < allocs_.size(); i++) {
        if (allocs_[i].a.allocation_id == allocation_id) {
            vkDestroyBuffer(device_, allocs_[i].a.buffer, nullptr);
            vkFreeMemory(device_, allocs_[i].a.memory, nullptr);
            resident_bytes_ -= allocs_[i].a.size;
            allocs_.erase(allocs_.begin() + (long)i);
            return true;
        }
    }
    return false;
}

bool VulkanResidencyManager::MarkUsed(uint64_t allocation_id) {
    for (auto& e : allocs_)
        if (e.a.allocation_id == allocation_id) { e.tick = ++tick_; return true; }
    return false;
}

void VulkanResidencyManager::SetBudget(uint64_t bytes) {
    budget_ = bytes;
    if (bytes != 0) evict_until_fits(0);
}

ResidencyStats VulkanResidencyManager::GetStats() const {
    ResidencyStats s;
    s.resident_bytes = resident_bytes_;
    s.allocation_count = allocs_.size();
    s.budget = budget_;
    s.evictions = evictions_;
    return s;
}

void VulkanResidencyManager::Shutdown() {
    for (auto& e : allocs_) {
        vkDestroyBuffer(device_, e.a.buffer, nullptr);
        vkFreeMemory(device_, e.a.memory, nullptr);
    }
    allocs_.clear();
    resident_bytes_ = 0;
    device_ = VK_NULL_HANDLE;
}

} } // namespaces
