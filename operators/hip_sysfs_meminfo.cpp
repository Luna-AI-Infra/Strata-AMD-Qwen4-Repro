// SPDX-License-Identifier: MIT
// Opt-in Linux HIP compatibility: conservatively size VRAM when native memory
// reporting returns invalid-value. Never changes compute or allocation APIs.
#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <string>
#include <atomic>
#include <algorithm>
static bool read_uint(const std::string& p,uint64_t& x){std::ifstream f(p);return bool(f>>x);}
extern "C" hipError_t hipMemGetInfo(size_t* free_b,size_t* total_b){
 using Query=hipError_t(*)(size_t*,size_t*);static auto real=(Query)dlsym(RTLD_NEXT,"hipMemGetInfo");
 if(!real)return hipErrorUnknown;
 const hipError_t rc=real(free_b,total_b);
 const char* e=std::getenv("STRATA_HIP_SYSFS_MEMINFO");
 if(rc!=hipErrorInvalidValue || !free_b || !total_b || !e || std::strcmp(e,"1"))return rc;
 using Get=hipError_t(*)(int*);using PCI=hipError_t(*)(char*,int,int);using Total=hipError_t(*)(size_t*,int);using Last=hipError_t(*)();
 static auto get=(Get)dlsym(RTLD_NEXT,"hipGetDevice");static auto pci=(PCI)dlsym(RTLD_NEXT,"hipDeviceGetPCIBusId");static auto total=(Total)dlsym(RTLD_NEXT,"hipDeviceTotalMem");static auto last=(Last)dlsym(RTLD_NEXT,"hipGetLastError");
 if(!get||!pci||!total||!last)return rc;
 int dev=0;char bus[32]={};size_t native_total=0;
 if(get(&dev)!=hipSuccess || pci(bus,sizeof(bus),dev)!=hipSuccess || total(&native_total,dev)!=hipSuccess)return rc;
 if(std::strlen(bus)!=12)return rc;
 for(int i=0;i<12;++i)if(i==4||i==7){if(bus[i]!=':')return rc;}else if(i==10){if(bus[i]!='.')return rc;}else if(!((bus[i]>='0'&&bus[i]<='9')||(bus[i]>='a'&&bus[i]<='f')||(bus[i]>='A'&&bus[i]<='F')))return rc;
 std::string root=std::string("/sys/bus/pci/devices/")+bus;uint64_t cap=0,used0=0,used1=0;
 if(!read_uint(root+"/mem_info_vram_total",cap)||!read_uint(root+"/mem_info_vram_used",used0)||!read_uint(root+"/mem_info_vram_used",used1))return rc;
 uint64_t used=std::max(used0,used1);constexpr uint64_t headroom=64ull<<20;
 if(cap!=native_total || cap<(256ull<<20) || cap>(1ull<<40) || used>cap)return rc;
 *total_b=cap;*free_b=cap-used>headroom?cap-used-headroom:0;
 (void)last();static std::atomic<bool> said{false};
 if(!said.exchange(true))std::fprintf(stderr,"STRATA_HIP_SYSFS_MEMINFO: native query returned invalid-value; PCI%s total%zu free%zu using sysfs VRAM-used and extra64MiB headroom; opt-in only, existing reserve applies too\n",bus,*total_b,*free_b);
 return hipSuccess;
}
