#include "moefs/gpu/vulkan_upload.hpp"
#include <cstring>

namespace moefs { namespace gpu {

bool VulkanUploadManager::Init(VkDevice device, VkPhysicalDevice phys, VkQueue queue, uint32_t qf) {
    device_ = device; phys_ = phys; queue_ = queue; qf_ = qf;
    VkCommandPoolCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.queueFamilyIndex = qf;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(device_, &cpi, nullptr, &pool_) != VK_SUCCESS) return false;
    return true;
}

UploadTicket VulkanUploadManager::Upload(const void* data, uint64_t size, VkBuffer dst, uint32_t memory_type) {
    UploadTicket t{};
    t.ticket_id = next_id_++;
    // create staging buffer
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkCreateBuffer(device_, &bci, nullptr, &t.staging_buf);
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(device_, t.staging_buf, &mr);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = memory_type;
    vkAllocateMemory(device_, &mai, nullptr, &t.staging_mem);
    vkBindBufferMemory(device_, t.staging_buf, t.staging_mem, 0);
    // map and copy
    void* mapped = nullptr;
    vkMapMemory(device_, t.staging_mem, 0, size, 0, &mapped);
    std::memcpy(mapped, data, size);
    vkUnmapMemory(device_, t.staging_mem);
    // command buffer
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    vkAllocateCommandBuffers(device_, &cbai, &cb);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkBufferCopy copy{}; copy.size = size;
    vkCmdCopyBuffer(cb, t.staging_buf, dst, 1, &copy);
    vkEndCommandBuffer(cb);
    // fence
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(device_, &fci, nullptr, &t.fence);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vkQueueSubmit(queue_, 1, &si, t.fence);
    t.dst = dst;
    t.completed = false;
    return t;
}

bool VulkanUploadManager::IsComplete(UploadTicket& t) {
    if (t.completed) return true;
    if (vkGetFenceStatus(device_, t.fence) == VK_SUCCESS) { t.completed = true; return true; }
    return false;
}

void VulkanUploadManager::Wait(UploadTicket& t) {
    vkWaitForFences(device_, 1, &t.fence, VK_TRUE, UINT64_MAX);
    t.completed = true;
}

void VulkanUploadManager::Shutdown() {
    pool_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

} } // namespaces