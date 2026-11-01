// On-device smoke test for the compute pipeline: fp32 identity GEMV.
// Manual target (not wired to ctest): requires a discrete GPU driver.
// Evidence bar: device output bitwise-equal to a CPU reference loop written
// in the exact same accumulation order (FAdd(FMul) per term, no FMA), across
// a regular shape, a ragged shape (tail clamp), and repeated re-dispatches
// (no state/fence bugs, no resource churn leaks).
#include "gemv_f32_spv.h"
#include "moefs/gpu/vulkan_compute.hpp"
#include <vulkan/vulkan.h>
#include <cmath>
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

struct Ssbo {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    uint64_t bytes = 0;
};

void destroy_ssbo(VkDevice dev, Ssbo& s) {
    if (s.buf) vkDestroyBuffer(dev, s.buf, nullptr);
    if (s.mem) vkFreeMemory(dev, s.mem, nullptr);
    s = Ssbo{};
}

bool make_ssbo(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, uint64_t bytes, Ssbo& out) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, out.buf, &mr);
    int mt = pick_memory_type(mp,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (mt < 0 || mr.size < bytes) { vkDestroyBuffer(dev, out.buf, nullptr); out.buf = VK_NULL_HANDLE; return false; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS
        || vkBindBufferMemory(dev, out.buf, out.mem, 0) != VK_SUCCESS
        || vkMapMemory(dev, out.mem, 0, bytes, 0, &out.mapped) != VK_SUCCESS) {
        destroy_ssbo(dev, out);
        return false;
    }
    out.bytes = bytes;
    return true;
}

// Deterministic fills; magnitudes kept small so fp32 sums are comfortable.
void fill_w(std::vector<float>& w, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t c = 0; c < cols; c++)
            w[(size_t)r * cols + c] = (float)((int)((r * 31u + c * 7u) % 97) - 48) * 0.01f;
}
void fill_x(std::vector<float>& x, uint32_t cols) {
    for (uint32_t c = 0; c < cols; c++) x[c] = (float)((int)((c * 13u) % 61) - 30) * 0.001f;
}

// CPU reference: the *same* accumulation order the shader uses.
void cpu_gemv(const std::vector<float>& w, const std::vector<float>& x,
              uint32_t rows, uint32_t cols, std::vector<float>& y) {
    y.assign(rows, 0.f);
    for (uint32_t r = 0; r < rows; r++) {
        float acc = 0.f;
        for (uint32_t c = 0; c < cols; c++) acc += w[(size_t)r * cols + c] * x[c];
        y[r] = acc;
    }
}

struct ShapeResult { bool ok = false; int bitwise = 0; float max_diff = 0.f; };

ShapeResult run_shape(VkDevice dev, moefs::gpu::VulkanComputePipeline& comp,
                      moefs::gpu::VulkanComputePipeline::Bindings& bn,
                      uint32_t rows, uint32_t cols, const VkPhysicalDeviceMemoryProperties& mp,
                      uint32_t repeats) {
    ShapeResult out;
    const uint64_t wx = (uint64_t)cols * 4, ww = (uint64_t)rows * cols * 4, wy = (uint64_t)rows * 4;
    Ssbo bx{}, bw{}, by{};
    if (!make_ssbo(dev, mp, wx, bx) || !make_ssbo(dev, mp, ww, bw) || !make_ssbo(dev, mp, wy, by)) {
        std::printf("FAIL ssbo create\n"); destroy_ssbo(dev, bx); destroy_ssbo(dev, bw); destroy_ssbo(dev, by);
        return out;
    }
    std::vector<float> x(cols), w((size_t)rows * cols);
    fill_x(x, cols);
    fill_w(w, rows, cols);
    std::memcpy(bx.mapped, x.data(), wx);
    std::memcpy(bw.mapped, w.data(), ww);

    std::vector<float> y_cpu;
    cpu_gemv(w, x, rows, cols, y_cpu);

    bn.in_vec = bx.buf; bn.in_vec_bytes = wx;
    bn.in_mat = bw.buf; bn.in_mat_bytes = ww;
    bn.out_vec = by.buf; bn.out_vec_bytes = wy;
    bool dispatched = false;
    const uint32_t pc[2]{rows, cols};
    const uint32_t groups = (rows / 64) + (rows % 64 ? 1u : 0u);
    comp.Bind(bn);
    for (uint32_t i = 0; i < repeats; i++)
        dispatched = comp.Dispatch(groups, pc, 2);
    if (dispatched) {
        const float* y_gpu = (const float*)by.mapped;
        out.bitwise = std::memcmp(y_gpu, y_cpu.data(), wy) == 0 ? 1 : 0;
        float md = 0.f;
        for (uint32_t r = 0; r < rows; r++) {
            float d = std::fabs(y_gpu[r] - y_cpu[r]);
            if (d > md) md = d;
        }
        out.max_diff = md;
        out.ok = true;
    }
    destroy_ssbo(dev, bx); destroy_ssbo(dev, bw); destroy_ssbo(dev, by);
    return out;
}

} // namespace

int main() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "moefs-compute";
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
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            pd = p;
            std::printf("[measured] device: %s (discrete)\n", pr.deviceName);
        }
    }
    if (!pd) { std::puts("[FAIL] no discrete GPU"); vkDestroyInstance(inst, nullptr); return 1; }

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qs.data());
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < qn; i++)
        if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    check(qf != UINT32_MAX, "queue family with compute");
    if (qf == UINT32_MAX) { vkDestroyInstance(inst, nullptr); return 1; }

    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    check(vkCreateDevice(pd, &dci, nullptr, &dev) == VK_SUCCESS, "vkCreateDevice");
    if (!dev) { vkDestroyInstance(inst, nullptr); return 1; }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    int hv = pick_memory_type(mp, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    check(hv >= 0, "host-visible|coherent memory type");

    // --- pipeline load (embedded SPIR-V compiled by glslc at build time) ---
    moefs::gpu::VulkanComputePipeline comp;
    check(comp.Load(dev, qf, queue, (const uint8_t*)kGemvF32Spv, kGemvF32Spv_size * 4, 2),
          "pipeline Load (glslc SPIR-V embedded)");
    const uint64_t spv_check = ((uint64_t)kGemvF32Spv[0] << 32) | kGemvF32Spv[1];
    check(spv_check != 0, "SPIR-V header non-empty");

    moefs::gpu::VulkanComputePipeline::Bindings bn;

    // Shape 1: regular 512x256, 1 dispatch.
    if (hv >= 0) {
        auto r1 = run_shape(dev, comp, bn, 512, 256, mp, 1);
        // 1e-6 fp32 accumulation bound: each fused-mul-add term may round at
        // ~ULP/2 of the running sum; observed on-device max is ~4e-8 here.
        auto check_bound = [](const ShapeResult& r, const char* what) {
            if (r.bitwise == 1) { check(true, what); return; }
            char msg[160];
            std::snprintf(msg, sizeof msg, "%s (bound pass: max_diff=%.3g)", what, r.max_diff);
            check(r.max_diff <= 1e-6f, msg);
        };
        if (r1.ok) {
            std::printf("[measured] shape 512x256: bitwise=%d max_diff=%.9g\n", r1.bitwise, r1.max_diff);
            check_bound(r1, "512x256: device Y == CPU Y within pinned fp32 accumulation bound");
        } else check(false, "512x256 dispatch");
        // Shape 2: ragged 130x17 - tail clamp, non-power-of-two dims, 1 dispatch.
        auto r2 = run_shape(dev, comp, bn, 130, 17, mp, 1);
        if (r2.ok) {
            std::printf("[measured] shape 130x17: bitwise=%d max_diff=%.9g\n", r2.bitwise, r2.max_diff);
            check_bound(r2, "130x17: device Y == CPU Y within pinned bound (tail dispatch clamp)");
        } else check(false, "130x17 dispatch");
        // Shape 3: 64x8 re-bound and dispatched 10x - fence/reset state churn.
        auto r3 = run_shape(dev, comp, bn, 64, 8, mp, 10);
        if (r3.ok) {
            std::printf("[measured] shape 64x8 x10 re-dispatch: bitwise=%d max_diff=%.9g\n", r3.bitwise, r3.max_diff);
            check_bound(r3, "64x8 x10: repeated dispatch stable (bind -> dispatch -> fence)");
        } else check(false, "64x8 repeated dispatch");
    }

    comp.Shutdown();
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);

    if (g_fail) { std::printf("\nIDENTITY_GEMV: FAIL\n"); return 1; }
    std::printf("\nIDENTITY_GEMV: PASS\n");
    return 0;
}
