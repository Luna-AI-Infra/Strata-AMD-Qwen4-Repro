// SPDX-License-Identifier: MIT
// Q4-AMD-03: opt-in register-tiled real GEMM. Input conversions are exact,
// accumulation remains FP32; output dtype follows the original call.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace {
bool enabled() {
    const char* v=std::getenv("STRATA_AMD_REG_GEMM");
    return v && std::strcmp(v,"1")==0;
}
__device__ __forceinline__ float read_value(const void* p,int t,size_t i) {
    if(t==HIPBLAS_R_32F)return static_cast<const float*>(p)[i];
    if(t==HIPBLAS_R_16F)return __half2float(static_cast<const __half*>(p)[i]);
    return __uint_as_float(unsigned(static_cast<const unsigned short*>(p)[i])<<16);
}
template<int BM,int BN,int BK>
__global__ __launch_bounds__(256) void register_gemm(
    int ta,int tb,int m,int n,int k,float alpha,const void* A,int at,int lda,
    const void* B,int bt,int ldb,float beta,void* C,int ct,int ldc,
    long long sa,long long sb,long long sc) {
    constexpr int RM=BM/16,RN=BN/16;
    const char* a=static_cast<const char*>(A)+size_t(blockIdx.z)*sa*(at==HIPBLAS_R_32F?4:2);
    const char* b=static_cast<const char*>(B)+size_t(blockIdx.z)*sb*(bt==HIPBLAS_R_32F?4:2);
    char* c=static_cast<char*>(C)+size_t(blockIdx.z)*sc*(ct==HIPBLAS_R_32F?4:2);
    const int tx=threadIdx.x,ty=threadIdx.y,tid=ty*16+tx;
    const int row0=blockIdx.x*BM,col0=blockIdx.y*BN;
    __shared__ float aa[BK][BM+1],bb[BK][BN+1];
    float acc[RM][RN]={};
    for(int z=0;z<k;z+=BK) {
        for(int i=tid;i<BM*BK;i+=256) {
            const int r=ta==HIPBLAS_OP_N?i%BM:i/BK;
            const int q=ta==HIPBLAS_OP_N?i/BM:i%BK;
            const int rr=row0+r,kk=z+q;
            aa[q][r]=(rr<m && kk<k)?read_value(a,at,ta==HIPBLAS_OP_N?rr+size_t(kk)*lda:kk+size_t(rr)*lda):0.f;
        }
        for(int i=tid;i<BN*BK;i+=256) {
            const int col=tb==HIPBLAS_OP_N?i/BK:i%BN;
            const int q=tb==HIPBLAS_OP_N?i%BK:i/BN;
            const int cc=col0+col,kk=z+q;
            bb[q][col]=(cc<n && kk<k)?read_value(b,bt,tb==HIPBLAS_OP_N?kk+size_t(cc)*ldb:cc+size_t(kk)*ldb):0.f;
        }
        __syncthreads();
#pragma unroll
        for(int q=0;q<BK;++q) {
            float av[RM],bv[RN];
#pragma unroll
            for(int r=0;r<RM;++r)av[r]=aa[q][tx+r*16];
#pragma unroll
            for(int col=0;col<RN;++col)bv[col]=bb[q][ty+col*16];
#pragma unroll
            for(int r=0;r<RM;++r)
#pragma unroll
                for(int col=0;col<RN;++col)acc[r][col]=fmaf(av[r],bv[col],acc[r][col]);
        }
        __syncthreads();
    }
#pragma unroll
    for(int r=0;r<RM;++r)
#pragma unroll
        for(int col=0;col<RN;++col) {
            const int rr=row0+tx+r*16,cc=col0+ty+col*16;
            if(rr<m && cc<n) {
                const size_t i=rr+size_t(cc)*ldc;
                float v=alpha*acc[r][col];
                if(beta!=0.f)v=fmaf(beta,read_value(c,ct,i),v);
                if(ct==HIPBLAS_R_32F)static_cast<float*>(static_cast<void*>(c))[i]=v;
                else static_cast<__half*>(static_cast<void*>(c))[i]=__float2half(v);
            }
        }
}

template<int DT> __device__ __forceinline__ float read_typed(const void* p,size_t i) {
    if constexpr(DT==0)return static_cast<const float*>(p)[i];
    else if constexpr(DT==1)return __half2float(static_cast<const __half*>(p)[i]);
    else return __uint_as_float(unsigned(static_cast<const unsigned short*>(p)[i])<<16);
}
template<int BM,int BN,int BK,int DT>
__global__ __launch_bounds__(256) void typed_tn_gemm(
    int ta,int tb,int m,int n,int k,float alpha,const void* A,int at,int lda,
    const void* B,int bt,int ldb,float beta,void* C,int ct,int ldc,
    long long sa,long long sb,long long sc) {
    constexpr int RM=BM/16,RN=BN/16;
    const char* a=static_cast<const char*>(A)+size_t(blockIdx.z)*sa*(DT==0?4:2);
    const char* b=static_cast<const char*>(B)+size_t(blockIdx.z)*sb*(DT==0?4:2);
    char* c=static_cast<char*>(C)+size_t(blockIdx.z)*sc*(ct==HIPBLAS_R_32F?4:2);
    const int tx=threadIdx.x,ty=threadIdx.y,tid=ty*16+tx;
    const int row0=blockIdx.x*BM,col0=blockIdx.y*BN;
    __shared__ float aa[BK][BM+1],bb[BK][BN+1];
    float acc[RM][RN]={};
    for(int z=0;z<k;z+=BK) {
        for(int i=tid;i<BM*BK;i+=256) {
            const int r=i/BK;
            const int q=i%BK;
            const int rr=row0+r,kk=z+q;
            aa[q][r]=(rr<m && kk<k)?read_typed<DT>(a,kk+size_t(rr)*lda):0.f;
        }
        for(int i=tid;i<BN*BK;i+=256) {
            const int col=i/BK;
            const int q=i%BK;
            const int cc=col0+col,kk=z+q;
            bb[q][col]=(cc<n && kk<k)?read_typed<DT>(b,kk+size_t(cc)*ldb):0.f;
        }
        __syncthreads();
#pragma unroll
        for(int q=0;q<BK;++q) {
            float av[RM],bv[RN];
#pragma unroll
            for(int r=0;r<RM;++r)av[r]=aa[q][tx+r*16];
#pragma unroll
            for(int col=0;col<RN;++col)bv[col]=bb[q][ty+col*16];
#pragma unroll
            for(int r=0;r<RM;++r)
#pragma unroll
                for(int col=0;col<RN;++col)acc[r][col]=fmaf(av[r],bv[col],acc[r][col]);
        }
        __syncthreads();
    }
#pragma unroll
    for(int r=0;r<RM;++r)
#pragma unroll
        for(int col=0;col<RN;++col) {
            const int rr=row0+tx+r*16,cc=col0+ty+col*16;
            if(rr<m && cc<n) {
                const size_t i=rr+size_t(cc)*ldc;
                float v=alpha*acc[r][col];
                if(beta!=0.f)v=fmaf(beta,read_value(c,ct,i),v);
                if(ct==HIPBLAS_R_32F)static_cast<float*>(static_cast<void*>(c))[i]=v;
                else static_cast<__half*>(static_cast<void*>(c))[i]=__float2half(v);
            }
        }
}

int tile_mode() {
    static const int mode=[] {
        const char* v=std::getenv("STRATA_AMD_GEMM_TILE");
        if(!v || std::strcmp(v,"auto")==0)return 0;
        if(std::strcmp(v,"32")==0)return 1;
        if(std::strcmp(v,"64")==0)return 2;
        if(std::strcmp(v,"64k32")==0)return 3;
        return -1;
    }();
    return mode;
}
bool supported(hipblasDatatype_t a,hipblasDatatype_t b,hipblasDatatype_t c) {
    return (a==HIPBLAS_R_32F||a==HIPBLAS_R_16F||a==HIPBLAS_R_16B) &&
           (b==HIPBLAS_R_32F||b==HIPBLAS_R_16F||b==HIPBLAS_R_16B) &&
           (c==HIPBLAS_R_32F||c==HIPBLAS_R_16F);
}
hipblasStatus_t launch(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,
    int m,int n,int k,const float* alpha,const void* a,hipblasDatatype_t at,int lda,
    const void* b,hipblasDatatype_t bt,int ldb,const float* beta,void* c,
    hipblasDatatype_t ct,int ldc,long long sa=0,long long sb=0,long long sc=0,int batch=1) {
    hipblasPointerMode_t pointer_mode;hipStream_t stream;
    if(hipblasGetPointerMode(h,&pointer_mode)!=HIPBLAS_STATUS_SUCCESS || pointer_mode!=HIPBLAS_POINTER_MODE_HOST)
        return HIPBLAS_STATUS_NOT_SUPPORTED;
    if(hipblasGetStream(h,&stream)!=HIPBLAS_STATUS_SUCCESS)return HIPBLAS_STATUS_INTERNAL_ERROR;
    if(m<0||n<0||k<0||batch<0||lda<=0||ldb<=0||ldc<m||!alpha||!beta)return HIPBLAS_STATUS_INVALID_VALUE;
    if(m==0||n==0||batch==0)return HIPBLAS_STATUS_SUCCESS;
    int tile=tile_mode();
    if(tile<0)return HIPBLAS_STATUS_INVALID_VALUE;
    if(tile==0) {
        static std::atomic<int> units[64]{};
        int device=0;if(hipGetDevice(&device)!=hipSuccess||device<0||device>=64)return HIPBLAS_STATUS_INTERNAL_ERROR;
        int cu=units[device].load(std::memory_order_relaxed);
        if(!cu){hipDeviceProp_t p{};if(hipGetDeviceProperties(&p,device)!=hipSuccess)return HIPBLAS_STATUS_INTERNAL_ERROR;cu=p.multiProcessorCount;units[device].store(cu,std::memory_order_relaxed);}
        const long long blocks=((m+63)/64LL)*((n+63)/64LL);
        tile=blocks<2LL*cu?1:2;
    }
    // Match the real prefill TN, matching-input-dtype, F32-output hot path.
    // All other ABIs/layouts retain the tested generic implementation.
    if(ta==HIPBLAS_OP_T && tb==HIPBLAS_OP_N && at==bt && ct==HIPBLAS_R_32F) {
#define TYPED_CASE(DT) \
        if(tile==1)typed_tn_gemm<32,32,16,DT><<<dim3((m+31)/32,(n+31)/32,batch),dim3(16,16),0,stream>>>(ta,tb,m,n,k,*alpha,a,at,lda,b,bt,ldb,*beta,c,ct,ldc,sa,sb,sc); \
        else if(tile==2)typed_tn_gemm<64,64,16,DT><<<dim3((m+63)/64,(n+63)/64,batch),dim3(16,16),0,stream>>>(ta,tb,m,n,k,*alpha,a,at,lda,b,bt,ldb,*beta,c,ct,ldc,sa,sb,sc); \
        else typed_tn_gemm<64,64,32,DT><<<dim3((m+63)/64,(n+63)/64,batch),dim3(16,16),0,stream>>>(ta,tb,m,n,k,*alpha,a,at,lda,b,bt,ldb,*beta,c,ct,ldc,sa,sb,sc);
        if(at==HIPBLAS_R_32F){TYPED_CASE(0)}
        else if(at==HIPBLAS_R_16F){TYPED_CASE(1)}
        else {TYPED_CASE(2)}
#undef TYPED_CASE
        return hipGetLastError()==hipSuccess?HIPBLAS_STATUS_SUCCESS:HIPBLAS_STATUS_EXECUTION_FAILED;
    }
    const dim3 threads(16,16);
    if(tile==1)register_gemm<32,32,16><<<dim3((m+31)/32,(n+31)/32,batch),threads,0,stream>>>(ta,tb,m,n,k,*alpha,a,at,lda,b,bt,ldb,*beta,c,ct,ldc,sa,sb,sc);
    else if(tile==2)register_gemm<64,64,16><<<dim3((m+63)/64,(n+63)/64,batch),threads,0,stream>>>(ta,tb,m,n,k,*alpha,a,at,lda,b,bt,ldb,*beta,c,ct,ldc,sa,sb,sc);
    else register_gemm<64,64,32><<<dim3((m+63)/64,(n+63)/64,batch),threads,0,stream>>>(ta,tb,m,n,k,*alpha,a,at,lda,b,bt,ldb,*beta,c,ct,ldc,sa,sb,sc);
    return hipGetLastError()==hipSuccess?HIPBLAS_STATUS_SUCCESS:HIPBLAS_STATUS_EXECUTION_FAILED;
}
hipblasDatatype_t dtype(hipDataType t) {
    return t==HIP_R_32F?HIPBLAS_R_32F:t==HIP_R_16F?HIPBLAS_R_16F:t==HIP_R_16BF?HIPBLAS_R_16B:hipblasDatatype_t(-1);
}
}

extern "C" hipblasStatus_t hipblasGemmEx_v2(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,
    int m,int n,int k,const void* alpha,const void* a,hipDataType at,int lda,const void* b,hipDataType bt,
    int ldb,const void* beta,void* c,hipDataType ct,int ldc,hipblasComputeType_t compute,hipblasGemmAlgo_t algo) {
    using F=decltype(&hipblasGemmEx_v2);static F real=F(dlsym(RTLD_NEXT,"hipblasGemmEx_v2"));
    if(!enabled() || m<32 || n<16 || !supported(dtype(at),dtype(bt),dtype(ct)) ||
       (compute!=HIPBLAS_COMPUTE_32F && compute!=HIPBLAS_COMPUTE_32F_PEDANTIC))
        return real?real(h,ta,tb,m,n,k,alpha,a,at,lda,b,bt,ldb,beta,c,ct,ldc,compute,algo):HIPBLAS_STATUS_INTERNAL_ERROR;
    return launch(h,ta,tb,m,n,k,static_cast<const float*>(alpha),a,dtype(at),lda,b,dtype(bt),ldb,static_cast<const float*>(beta),c,dtype(ct),ldc);
}
extern "C" hipblasStatus_t hipblasGemmEx(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,
    int m,int n,int k,const void* alpha,const void* a,hipblasDatatype_t at,int lda,const void* b,hipblasDatatype_t bt,
    int ldb,const void* beta,void* c,hipblasDatatype_t ct,int ldc,hipblasDatatype_t compute,hipblasGemmAlgo_t algo) {
    using F=decltype(&hipblasGemmEx);static F real=F(dlsym(RTLD_NEXT,"hipblasGemmEx"));
    if(!enabled()||m<32||n<16||!supported(at,bt,ct)||compute!=HIPBLAS_R_32F)
        return real?real(h,ta,tb,m,n,k,alpha,a,at,lda,b,bt,ldb,beta,c,ct,ldc,compute,algo):HIPBLAS_STATUS_INTERNAL_ERROR;
    return launch(h,ta,tb,m,n,k,static_cast<const float*>(alpha),a,at,lda,b,bt,ldb,static_cast<const float*>(beta),c,ct,ldc);
}
extern "C" hipblasStatus_t hipblasSgemm(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,
    int m,int n,int k,const float* alpha,const float* a,int lda,const float* b,int ldb,const float* beta,float* c,int ldc) {
    using F=decltype(&hipblasSgemm);static F real=F(dlsym(RTLD_NEXT,"hipblasSgemm"));
    if(!enabled()||m<32||n<16)return real?real(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc):HIPBLAS_STATUS_INTERNAL_ERROR;
    return launch(h,ta,tb,m,n,k,alpha,a,HIPBLAS_R_32F,lda,b,HIPBLAS_R_32F,ldb,beta,c,HIPBLAS_R_32F,ldc);
}
extern "C" hipblasStatus_t hipblasSgemmStridedBatched(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,
    int m,int n,int k,const float* alpha,const float* a,int lda,long long sa,const float* b,int ldb,long long sb,
    const float* beta,float* c,int ldc,long long sc,int batch) {
    using F=decltype(&hipblasSgemmStridedBatched);static F real=F(dlsym(RTLD_NEXT,"hipblasSgemmStridedBatched"));
    if(!enabled()||m<32||n<16)return real?real(h,ta,tb,m,n,k,alpha,a,lda,sa,b,ldb,sb,beta,c,ldc,sc,batch):HIPBLAS_STATUS_INTERNAL_ERROR;
    return launch(h,ta,tb,m,n,k,alpha,a,HIPBLAS_R_32F,lda,b,HIPBLAS_R_32F,ldb,beta,c,HIPBLAS_R_32F,ldc,sa,sb,sc,batch);
}
