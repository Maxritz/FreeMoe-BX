#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <vulkan/vulkan.h>

namespace moefs { namespace gpu {

struct UploadTicket {
    uint64_t ticket_id = 0;
    VkBuffer dst = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool completed = false;
};

class IVulkanUploadManager {
public:
    virtual ~IVulkanUploadManager() = default;
    virtual bool Init(VkDevice device, VkPhysicalDevice phys, VkQueue queue, uint32_t queue_family) = 0;
    virtual UploadTicket Upload(const void* data, uint64_t size, VkBuffer dst, uint32_t memory_type) = 0;
    virtual bool IsComplete(UploadTicket& t) = 0;
    virtual void Wait(UploadTicket& t) = 0;
    virtual void Shutdown() = 0;
};

class VulkanUploadManager : public IVulkanUploadManager {
public:
    bool Init(VkDevice device, VkPhysicalDevice phys, VkQueue queue, uint32_t queue_family) override;
    UploadTicket Upload(const void* data, uint64_t size, VkBuffer dst, uint32_t memory_type) override;
    bool IsComplete(UploadTicket& t) override;
    void Wait(UploadTicket& t) override;
    void Shutdown() override;
private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t qf_ = 0;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    uint64_t next_id_ = 1;
};

} } // namespaces