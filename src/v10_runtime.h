// Host-only v10 runtime selection. No CU count is baked into a device kernel.
#pragma once
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdio>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace v10_runtime {
inline bool enabled() {
    static const bool value = [] {
        const char* s = std::getenv("APPLIO_HIP_V10");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    return value;
}
struct Profile {
    int device = -1;
    std::string arch;
    int compute_units = 0;
    int reported_multiprocessors = 0;
    int cu_per_multiprocessor = 1;
    int reported_physical_multiprocessors = 0;
    int physical_compute_units = 0, cooperative_compute_units = 0;
    bool cu_count_verified = false;
    uint64_t shared_mem_per_block = 0, shared_mem_per_multiprocessor = 0;
    uint64_t total_bytes = 0;
    bool rdna2 = false;
    bool flagship = false;
    int cache_slots = 96;
    uint64_t transform_budget = uint64_t(256) << 20;
    uint64_t weight_cache_budget = uint64_t(96) << 20;
    int split_t_target = 32;
};
struct HsaTopology {
    uint32_t domain = 0, bdf = 0;
    int physical_cu = 0, cooperative_cu = 0;
};
inline hsa_status_t read_hsa_topology(hsa_agent_t agent, void* data) {
    auto& wanted = *static_cast<HsaTopology*>(data);
    hsa_device_type_t type{};
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS ||
        type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
    uint32_t domain = 0, bdf = 0, physical = 0, cooperative = 0;
    if (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf) != HSA_STATUS_SUCCESS ||
        hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &domain) != HSA_STATUS_SUCCESS ||
        domain != wanted.domain || bdf != wanted.bdf) return HSA_STATUS_SUCCESS;
    if (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT), &physical) == HSA_STATUS_SUCCESS)
        wanted.physical_cu = static_cast<int>(physical);
    if (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT), &cooperative) == HSA_STATUS_SUCCESS)
        wanted.cooperative_cu = static_cast<int>(cooperative);
    return HSA_STATUS_SUCCESS;
}
inline Profile make_profile(int device) {
    hipDeviceProp_t p{};
    Profile r;
    r.device = device;
    if (hipGetDeviceProperties(&p, device) != hipSuccess) return r;
    r.arch = p.gcnArchName;
    const auto colon = r.arch.find(':');
    if (colon != std::string::npos) r.arch.resize(colon);
    r.reported_multiprocessors = p.multiProcessorCount;
    r.shared_mem_per_block = p.sharedMemPerBlock;
    r.shared_mem_per_multiprocessor = p.sharedMemPerMultiprocessor;
    r.total_bytes = p.totalGlobalMem;
    r.rdna2 = r.arch == "gfx1030" || r.arch == "gfx1031" || r.arch == "gfx1032";
    // ROCclr divides both HIP multiprocessor attributes by two in WGP mode.
    // Some installed runtimes also report per-MP LDS as 64 KiB in that mode,
    // so LDS ratios cannot identify the unit reliably. HSA's physical CU count
    // precedes this division. Match the exact PCI domain/bus/device/function.
    // Sources: ROCm/clr rocclr/device/rocm/rocdevice.cpp and hip_device_runtime.cpp.
    char pci[32]{};
    unsigned domain = 0, bus = 0, slot = 0, function = 0;
    HsaTopology topology;
    if (r.rdna2 && hipDeviceGetPCIBusId(pci, sizeof(pci), device) == hipSuccess &&
        std::sscanf(pci, "%x:%x:%x.%x", &domain, &bus, &slot, &function) == 4) {
        topology.domain = domain;
        topology.bdf = (bus << 8) | (slot << 3) | function;
        (void)hsa_iterate_agents(read_hsa_topology, &topology);
        r.physical_compute_units = topology.physical_cu;
        r.cooperative_compute_units = topology.cooperative_cu;
        if (hipDeviceGetAttribute(&r.reported_physical_multiprocessors,
                hipDeviceAttributePhysicalMultiProcessorCount, device) == hipSuccess &&
            r.reported_physical_multiprocessors > 0 &&
            (topology.physical_cu == r.reported_physical_multiprocessors ||
             topology.physical_cu == 2 * r.reported_physical_multiprocessors)) {
            r.cu_per_multiprocessor = topology.physical_cu / r.reported_physical_multiprocessors;
            r.cu_count_verified = true;
        }
    }
    // A missing topology leaves safe universal routing, never guessed flagship.
    r.compute_units = r.reported_multiprocessors * r.cu_per_multiprocessor;
    // Driver-reserved VRAM makes the reported 16-GiB board size slightly smaller.
    const bool hardware = r.cu_count_verified && r.arch == "gfx1030" &&
                          r.compute_units == 80 && r.physical_compute_units == 80 &&
                          r.total_bytes >= (uint64_t(15) << 30) &&
                          r.total_bytes <= (uint64_t(17) << 30);
    const char* requested = std::getenv("APPLIO_HIP_V10_GEAR");
    const bool universal = requested && std::string(requested) == "universal";
    r.flagship = hardware && !universal;
    r.cache_slots = r.flagship ? 128 : 96;
    r.transform_budget = r.flagship ? (uint64_t(512) << 20)
        : std::min<uint64_t>(uint64_t(256) << 20, std::max<uint64_t>(uint64_t(64) << 20, r.total_bytes / 32));
    r.weight_cache_budget = r.flagship ? (uint64_t(384) << 20) : (uint64_t(192) << 20);
    // Reserved diagnostic scheduling hint; currently not consumed by dispatch.
    r.split_t_target = r.flagship ? 80 : std::max(8, std::min(64, r.compute_units));
    return r;
}
inline const Profile& profile(int device) {
    // Map references stay valid across insertions; no tensors or HIP destructors here.
    static auto* profiles = new std::map<int, Profile>();
    static auto* mutex = new std::mutex();
    std::lock_guard<std::mutex> lock(*mutex);
    auto it = profiles->find(device);
    if (it == profiles->end()) it = profiles->emplace(device, make_profile(device)).first;
    return it->second;
}
inline const Profile& current_profile() {
    int device = 0;
    (void)hipGetDevice(&device);
    return profile(device);
}
inline int cache_slots(int device) {
    return enabled() ? profile(device).cache_slots : 16;
}
} // namespace v10_runtime
