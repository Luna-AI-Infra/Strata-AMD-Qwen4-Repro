#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <signal.h>
#include <unistd.h>
#include <cstdlib>
static volatile sig_atomic_t in_startup=1;
static void finish_startup(int){in_startup=0;const char m[]="STRATA_HIP_STARTUP_COPY done\n";write(2,m,sizeof(m)-1);}
__attribute__((constructor)) static void install_stage_signal(){if(getenv("STRATA_HIP_STARTUP_COPY")){struct sigaction a{};a.sa_handler=finish_startup;a.sa_flags=SA_RESTART;sigemptyset(&a.sa_mask);sigaction(SIGRTMIN+8,&a,nullptr);}}
static bool readonly_source(const void* p,size_t n){
 thread_local uintptr_t lo=0,hi=0;thread_local bool ro=false;
 uintptr_t x=(uintptr_t)p;if(x>=lo && n<=hi-x && x<hi)return ro;
 FILE* f=fopen("/proc/self/maps","r");if(!f)return false;char line[2048],perm[8];unsigned long a,b;bool found=false;
 while(fgets(line,sizeof(line),f))if(sscanf(line,"%lx-%lx %7s",&a,&b,perm)==3 && x>=a && x<b){lo=a;hi=b;ro=perm[0]=='r' && perm[1]!='w';found=n<=b-x && ro;if(found)fprintf(stderr,"STRATA_HIP_RO_STAGE map: %s",line);break;}
 fclose(f);return found;
}
extern "C" hipError_t hipMemcpy(void* d,const void* s,size_t n,hipMemcpyKind k){
 using Copy=hipError_t(*)(void*,const void*,size_t,hipMemcpyKind);static Copy real=(Copy)dlsym(RTLD_NEXT,"hipMemcpy");
 const bool private_copy=in_startup && getenv("STRATA_HIP_STARTUP_COPY");
 if(k!=hipMemcpyHostToDevice || n==0)return real(d,s,n,k);
 const bool ro=readonly_source(s,n);
 if(!private_copy && !ro)return real(d,s,n,k);
 using Alloc=hipError_t(*)(void**,size_t,unsigned);static Alloc alloc=(Alloc)dlsym(RTLD_NEXT,"hipHostMalloc");
 using Make=hipError_t(*)(hipStream_t*,unsigned);static Make make=(Make)dlsym(RTLD_NEXT,"hipStreamCreateWithFlags");
 using Async=hipError_t(*)(void*,const void*,size_t,hipMemcpyKind,hipStream_t);static Async async=(Async)dlsym(RTLD_NEXT,"hipMemcpyAsync");
 using Sync=hipError_t(*)(hipStream_t);static Sync sync=(Sync)dlsym(RTLD_NEXT,"hipStreamSynchronize");
 thread_local void* staging=nullptr;thread_local hipStream_t stream=nullptr;constexpr size_t cap=1u<<20;
 if(private_copy && !stream){auto r=make(&stream,hipStreamNonBlocking);if(r!=hipSuccess)return r;fprintf(stderr,"STRATA_HIP_STARTUP_COPY private nonblocking stream enabled; completion sync per upload\n");}
 if(!ro){auto r=async(d,s,n,k,stream);return r==hipSuccess?sync(stream):r;}
 if(!staging){auto r=alloc(&staging,cap,hipHostMallocDefault);if(r!=hipSuccess)return r;fprintf(stderr,"STRATA_HIP_RO_STAGE enabled: 1MiB writable pinned staging; exact byte copy\n");}
 for(size_t off=0;off<n;){size_t z=std::min(cap,n-off);memcpy(staging,(const char*)s+off,z);auto r=private_copy?async((char*)d+off,staging,z,k,stream):real((char*)d+off,staging,z,k);if(r!=hipSuccess)return r;if(private_copy){r=sync(stream);if(r!=hipSuccess)return r;}off+=z;}return hipSuccess;
}

extern "C" hipError_t hipHostRegister(void* p,size_t n,unsigned flags){
 using Reg=hipError_t(*)(void*,size_t,unsigned);static Reg reg=(Reg)dlsym(RTLD_NEXT,"hipHostRegister");
 if(getenv("STRATA_HIP_PREFAULT_REGISTER") && !(flags&hipHostRegisterReadOnly) && n>=(64u<<20)){
  fprintf(stderr,"STRATA_HIP_PREFAULT_REGISTER begin bytes=%zu\n",n);fflush(stderr);
  auto b=(volatile unsigned char*)p;for(size_t i=0;i<n;i+=4096){unsigned char v=b[i];b[i]=v;}
  __sync_synchronize();fprintf(stderr,"STRATA_HIP_PREFAULT_REGISTER touched writable pages before pin\n");fflush(stderr);
 }
 return reg(p,n,flags);
}
