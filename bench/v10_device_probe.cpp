#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdio>

static hsa_status_t show_agent(hsa_agent_t agent, void*) {
    hsa_device_type_t type{};
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS ||
        type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
    uint32_t cu = 0, coop = 0, bdf = 0, domain = 0;
    char name[64] = {};
    hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
    const auto cu_rc = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT), &cu);
    const auto coop_rc = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT), &coop);
    const auto bdf_rc = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf);
    const auto domain_rc = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &domain);
    std::printf("HSA name=%s cu=%u cu_rc=%d coop=%u coop_rc=%d bdf=%u bdf_rc=%d domain=%u domain_rc=%d\n",
        name, cu, int(cu_rc), coop, int(coop_rc), bdf, int(bdf_rc), domain, int(domain_rc));
    return HSA_STATUS_SUCCESS;
}
int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) return 1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, i) != hipSuccess) return 2;
        int physical = 0;
        const auto rc = hipDeviceGetAttribute(&physical, hipDeviceAttributePhysicalMultiProcessorCount, i);
        std::printf("HIP index=%d arch=%s raw_mp=%d physical_attr=%d attr_rc=%d block_lds=%zu mp_lds=%zu legacy_mp_lds=%zu BDF=%04x:%02x:%02x memory=%zu\n",
            i,p.gcnArchName,p.multiProcessorCount,physical,int(rc),p.sharedMemPerBlock,
            p.sharedMemPerMultiprocessor,p.maxSharedMemoryPerMultiProcessor,
            p.pciDomainID,p.pciBusID,p.pciDeviceID,p.totalGlobalMem);
    }
    const auto status = hsa_iterate_agents(show_agent, nullptr);
    return status == HSA_STATUS_SUCCESS ? 0 : 3;
}
