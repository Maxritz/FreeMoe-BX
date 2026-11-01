// On-device smoke test for Vulkan residency + upload managers.
// Manual target (not wired to ctest): requires a discrete GPU driver.
#include "moefs/gpu/vulkan_residency.hpp"
#include "moefs/gpu/vulkan_upload.hpp"
#include <vulkan/vulkan.h>
#include <cstring>
#include <cstdio>
#include <vector>

namespace {
bool g_fail = false;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", msg);
    if (!ok) g_fail = true;
}

int pick_memory_type(const VkPhysicalDeviceMemoryProperties& mp,
                     uint32_t require, uint32_t forbid) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        VkFlags f = mp.memoryTypes[i].propertyFlags;
        if ((f & require) == require && (f & forbid) == 0) return (int)i;
    }
    return -1;
}
} // namespace

int main() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "moefs-gputest";
    ai.applicationVersion = 1;
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { std::puts("[FAIL] vkCreateInstance"); return 1; }

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> phys(n);
    vkEnumeratePhysicalDevices(inst, &n, phys.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto p : phys) {
        VkPhysicalDeviceProperties pr{};
        vkGetPhysicalDeviceProperties(p, &pr);
        std::printf("[INFO] handle=%p: %s%s\n", (void*)p, pr.deviceName,
                    pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? " (discrete)" : "");
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pd = p;
    }
    if (!pd) { std::puts("[FAIL] no discrete GPU"); vkDestroyInstance(inst, nullptr); return 1; }

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qs.data());
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < qn; i++)
        if ((qs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
            == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) { qf = i; break; }
    check(qf != UINT32_MAX, "queue family with graphics|compute");

    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    check(vkCreateDevice(pd, &dci, nullptr, &dev) == VK_SUCCESS, "vkCreateDevice");
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    int dev_local = pick_memory_type(mp, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    int host_visible = pick_memory_type(mp, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    std::printf("[INFO] memory types: device-local=%d host-visible=%d\n", dev_local, host_visible);
    bool types_ok = dev_local >= 0 && host_visible >= 0;
    check(types_ok, "both memory types present");

    // --- Residency manager ---
    moefs::gpu::VulkanResidencyManager rm;
    check(rm.Init(dev, pd), "residency Init");
    const uint64_t kAllocBytes = 1u << 20;
    auto alloc = types_ok ? rm.Allocate(kAllocBytes, (uint32_t)dev_local) : std::nullopt;
    check(alloc.has_value(), "residency Allocate 1MiB device-local");
    if (alloc) {
        auto st = rm.GetStats();
        check(st.resident_bytes == kAllocBytes && st.allocation_count == 1, "residency stats after allocate");
        check(rm.Free(alloc->allocation_id), "residency free returned id");
        st = rm.GetStats();
        check(st.resident_bytes == 0 && st.allocation_count == 0, "residency stats after free");
        // re-allocate for the upload test
        alloc = rm.Allocate(kAllocBytes, (uint32_t)dev_local);
        check(alloc.has_value(), "residency re-allocate for upload target");
    }

    if (alloc && types_ok) {
        // --- Upload manager: staging copy -> device-local dst, then read back ---
        std::vector<unsigned char> pattern(256);
        for (int i = 0; i < 256; i++) pattern[i] = (unsigned char)((i * 7 + 3) & 0xFF);

        moefs::gpu::VulkanUploadManager um;
        check(um.Init(dev, pd, queue, qf), "upload Init");
        auto t = um.Upload(pattern.data(), pattern.size(), alloc->buffer, (uint32_t)host_visible);
        check(t.staging_buf != VK_NULL_HANDLE && t.fence != VK_NULL_HANDLE, "upload submitted with ticket");
        um.Wait(t);
        check(um.IsComplete(t), "upload fence complete after Wait");

        // host-visible readback buffer
        VkBufferCreateInfo rbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        rbci.size = pattern.size(); rbci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer rb = VK_NULL_HANDLE;
        check(vkCreateBuffer(dev, &rbci, nullptr, &rb) == VK_SUCCESS, "readback buffer create");
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, rb, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size; mai.memoryTypeIndex = (uint32_t)pick_memory_type(mp,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        VkDeviceMemory rmem = VK_NULL_HANDLE;
        bool rb_mem_ok = vkAllocateMemory(dev, &mai, nullptr, &rmem) == VK_SUCCESS
                      && vkBindBufferMemory(dev, rb, rmem, 0) == VK_SUCCESS;
        check(rb_mem_ok, "readback memory bind");
        if (rb_mem_ok) {
            VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            cpi.queueFamilyIndex = qf;
            VkCommandPool pool = VK_NULL_HANDLE;
            if (vkCreateCommandPool(dev, &cpi, nullptr, &pool) == VK_SUCCESS) {
                VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
                VkCommandBuffer cb = VK_NULL_HANDLE;
                vkAllocateCommandBuffers(dev, &cbai, &cb);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(cb, &bi);
                VkBufferCopy c{}; c.size = pattern.size();
                vkCmdCopyBuffer(cb, alloc->buffer, rb, 1, &c);
                vkEndCommandBuffer(cb);
                VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                VkFence f = VK_NULL_HANDLE; vkCreateFence(dev, &fci, nullptr, &f);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                vkQueueSubmit(queue, 1, &si, f);
                vkWaitForFences(dev, 1, &f, VK_TRUE, UINT64_MAX);
                vkDestroyFence(dev, f, nullptr);
                vkFreeCommandBuffers(dev, pool, 1, &cb);
                vkDestroyCommandPool(dev, pool, nullptr);

                void* m = nullptr;
                check(vkMapMemory(dev, rmem, 0, pattern.size(), 0, &m) == VK_SUCCESS, "readback map");
                bool match = m && std::memcmp(m, pattern.data(), pattern.size()) == 0;
                check(match, "upload round-trip bytes match (256 B pattern)");
                if (m) vkUnmapMemory(dev, rmem);
            }
        }
        vkDestroyBuffer(dev, rb, nullptr);
        if (rmem) vkFreeMemory(dev, rmem, nullptr);
        um.Shutdown();
    }

    // --- Residency budget + LRU eviction (on device) ---
    if (alloc && types_ok) {
        const int dlm = dev_local;
        rm.SetBudget(2ull * 1024 * 1024);
        auto b1 = rm.Allocate(1u << 20, (uint32_t)dlm);
        bool b_ok = b1.has_value();
        auto c1 = b_ok ? rm.Allocate(1u << 20, (uint32_t)dlm) : decltype(b1){};
        auto st = rm.GetStats();
        check(c1.has_value() && st.allocation_count == 2 && st.resident_bytes == 2ull * 1024 * 1024,
              "budget 2MiB evicts oldest (A) on third allocate");
        check(!rm.MarkUsed(alloc->allocation_id), "evicted A unknown to MarkUsed");
        auto d1 = rm.Allocate(1u << 20, (uint32_t)dlm);
        st = rm.GetStats();
        check(d1.has_value() && st.allocation_count == 2, "next LRU victim is B");
        check(rm.MarkUsed(c1->allocation_id), "C still resident and refreshable");
        check(!rm.MarkUsed(b1->allocation_id), "evicted B unknown to MarkUsed");
        auto huge = rm.Allocate(64ull * 1024 * 1024, (uint32_t)dlm);
        check(!huge.has_value(), "oversized allocation refused under budget");
        st = rm.GetStats();
        check(st.evictions >= 2, "eviction counter accumulated");
        rm.SetBudget(0);
        auto free1 = rm.Allocate(4ull * 1024 * 1024, (uint32_t)dlm);
        check(free1.has_value(), "unlimited budget accepts large allocation");
        if (free1) rm.Free(free1->allocation_id);
    }
    if (alloc) rm.Free(alloc->allocation_id);
    rm.Shutdown();
    vkDeviceWaitIdle(dev);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    std::printf("\n%s\n", g_fail ? "GPUTEST: FAIL" : "GPUTEST: PASS");
    return g_fail ? 1 : 0;
}
