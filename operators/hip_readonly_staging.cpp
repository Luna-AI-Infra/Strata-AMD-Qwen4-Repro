#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <algorithm>
static bool readonly_source(const void* p,size_t n){
 thread_local uintptr_t lo=0,hi=0;thread_local bool ro=false;
 uintptr_t x=(uintptr_t)p;if(x>=lo && n<=hi-x && x<hi)return ro;
 FILE* f=fopen("/proc/self/maps","r");if(!f)return false;char line[2048],perm[8];unsigned long a,b;bool found=false;
 while(fgets(line,sizeof(line),f))if(sscanf(line,"%lx-%lx %7s",&a,&b,perm)==3 && x>=a && x<b){lo=a;hi=b;ro=perm[0]=='r' && perm[1]!='w';found=n<=b-x && ro;if(found)fprintf(stderr,"STRATA_HIP_RO_STAGE map: %s",line);break;}
 fclose(f);return found;
}
extern "C" hipError_t hipMemcpy(void* d,const void* s,size_t n,hipMemcpyKind k){
 using Copy=hipError_t(*)(void*,const void*,size_t,hipMemcpyKind);static Copy real=(Copy)dlsym(RTLD_NEXT,"hipMemcpy");
 if(k!=hipMemcpyHostToDevice || n==0 || !readonly_source(s,n))return real(d,s,n,k);
 using Alloc=hipError_t(*)(void**,size_t,unsigned);static Alloc alloc=(Alloc)dlsym(RTLD_NEXT,"hipHostMalloc");
 thread_local void* staging=nullptr;constexpr size_t cap=1u<<20;
 if(!staging){auto r=alloc(&staging,cap,hipHostMallocDefault);if(r!=hipSuccess)return r;fprintf(stderr,"STRATA_HIP_RO_STAGE enabled: 1MiB writable pinned staging; synchronous read-only H2D only; exact byte copy\n");}
 for(size_t off=0;off<n;){size_t z=std::min(cap,n-off);memcpy(staging,(const char*)s+off,z);auto r=real((char*)d+off,staging,z,k);if(r!=hipSuccess)return r;off+=z;}return hipSuccess;
}
