#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <dlfcn.h>
#include <cmath>
#include <cstdlib>
#include <cstdio>
__device__ float loadx(const void*p,int t,size_t i){if(t==HIPBLAS_R_32F)return ((const float*)p)[i];if(t==HIPBLAS_R_16F)return __half2float(((const __half*)p)[i]);return __uint_as_float((unsigned)((const unsigned short*)p)[i]<<16);}
__global__ void portable_gemm(int ta,int tb,int m,int n,int k,float alpha,const void*A,int at,int lda,const void*B,int bt,int ldb,float beta,void*C,int ct,int ldc,long long sa,long long sb,long long sc){
 const char*a=(const char*)A+(size_t)blockIdx.z*sa*(at==HIPBLAS_R_32F?4:2);const char*b=(const char*)B+(size_t)blockIdx.z*sb*(bt==HIPBLAS_R_32F?4:2);char*c=(char*)C+(size_t)blockIdx.z*sc*(ct==HIPBLAS_R_32F?4:2);
 int row=blockIdx.x*16+threadIdx.x,col=blockIdx.y*16+threadIdx.y;__shared__ float x[16][16],y[16][16];float sum=0;
 for(int z=0;z<k;z+=16){int ak=z+threadIdx.y,bk=z+threadIdx.x;x[threadIdx.y][threadIdx.x]=(row<m && ak<k)?loadx(a,at,ta==HIPBLAS_OP_N?row+(size_t)ak*lda:ak+(size_t)row*lda):0;y[threadIdx.y][threadIdx.x]=(col<n && bk<k)?loadx(b,bt,tb==HIPBLAS_OP_N?bk+(size_t)col*ldb:col+(size_t)bk*ldb):0;__syncthreads();for(int t=0;t<16;t++)sum=fmaf(x[t][threadIdx.x],y[threadIdx.y][t],sum);__syncthreads();}
 if(row<m && col<n){size_t i=row+(size_t)col*ldc;float v=alpha*sum;if(beta!=0)v=fmaf(beta,loadx(c,ct,i),v);if(ct==HIPBLAS_R_32F)((float*)c)[i]=v;else ((__half*)c)[i]=__float2half(v);}
}
static hipblasStatus_t launch(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,int m,int n,int k,const float*alpha,const void*A,hipblasDatatype_t at,int lda,const void*B,hipblasDatatype_t bt,int ldb,const float*beta,void*C,hipblasDatatype_t ct,int ldc,long long sa=0,long long sb=0,long long sc=0,int batch=1){
 if((at!=HIPBLAS_R_32F&&at!=HIPBLAS_R_16F&&at!=HIPBLAS_R_16B)||(bt!=HIPBLAS_R_32F&&bt!=HIPBLAS_R_16F&&bt!=HIPBLAS_R_16B)||(ct!=HIPBLAS_R_32F&&ct!=HIPBLAS_R_16F))return HIPBLAS_STATUS_NOT_SUPPORTED;
 hipblasPointerMode_t mode;hipStream_t stream;if(hipblasGetPointerMode(h,&mode)!=HIPBLAS_STATUS_SUCCESS||mode!=HIPBLAS_POINTER_MODE_HOST||hipblasGetStream(h,&stream)!=HIPBLAS_STATUS_SUCCESS)return HIPBLAS_STATUS_NOT_SUPPORTED;
 if(m<=0||n<=0||batch<=0)return HIPBLAS_STATUS_SUCCESS;
 portable_gemm<<<dim3((m+15)/16,(n+15)/16,batch),dim3(16,16),0,stream>>>((int)ta,(int)tb,m,n,k,*alpha,A,at,lda,B,bt,ldb,*beta,C,ct,ldc,sa,sb,sc);
 return hipGetLastError()==hipSuccess?HIPBLAS_STATUS_SUCCESS:HIPBLAS_STATUS_EXECUTION_FAILED;
}
extern "C" hipblasStatus_t hipblasGemmEx(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,int m,int n,int k,const void*alpha,const void*A,hipblasDatatype_t at,int lda,const void*B,hipblasDatatype_t bt,int ldb,const void*beta,void*C,hipblasDatatype_t ct,int ldc,hipblasDatatype_t compute,hipblasGemmAlgo_t algo){
 if(!getenv("STRATA_GFX803_PORTABLE_GEMM")){using F=decltype(&hipblasGemmEx);return ((F)dlsym(RTLD_NEXT,"hipblasGemmEx"))(h,ta,tb,m,n,k,alpha,A,at,lda,B,bt,ldb,beta,C,ct,ldc,compute,algo);}if(compute!=HIPBLAS_R_32F)return HIPBLAS_STATUS_NOT_SUPPORTED;return launch(h,ta,tb,m,n,k,(const float*)alpha,A,at,lda,B,bt,ldb,(const float*)beta,C,ct,ldc);
}
extern "C" hipblasStatus_t hipblasSgemm(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,int m,int n,int k,const float*alpha,const float*A,int lda,const float*B,int ldb,const float*beta,float*C,int ldc){
 if(!getenv("STRATA_GFX803_PORTABLE_GEMM")){using F=decltype(&hipblasSgemm);return ((F)dlsym(RTLD_NEXT,"hipblasSgemm"))(h,ta,tb,m,n,k,alpha,A,lda,B,ldb,beta,C,ldc);}return launch(h,ta,tb,m,n,k,alpha,A,HIPBLAS_R_32F,lda,B,HIPBLAS_R_32F,ldb,beta,C,HIPBLAS_R_32F,ldc);
}
extern "C" hipblasStatus_t hipblasSgemmStridedBatched(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,int m,int n,int k,const float*alpha,const float*A,int lda,long long sa,const float*B,int ldb,long long sb,const float*beta,float*C,int ldc,long long sc,int batch){
 if(!getenv("STRATA_GFX803_PORTABLE_GEMM")){using F=decltype(&hipblasSgemmStridedBatched);return ((F)dlsym(RTLD_NEXT,"hipblasSgemmStridedBatched"))(h,ta,tb,m,n,k,alpha,A,lda,sa,B,ldb,sb,beta,C,ldc,sc,batch);}return launch(h,ta,tb,m,n,k,alpha,A,HIPBLAS_R_32F,lda,B,HIPBLAS_R_32F,ldb,beta,C,HIPBLAS_R_32F,ldc,sa,sb,sc,batch);
}extern "C" hipblasStatus_t hipblasGemmEx_v2(hipblasHandle_t h,hipblasOperation_t ta,hipblasOperation_t tb,int m,int n,int k,const void*alpha,const void*A,hipDataType at,int lda,const void*B,hipDataType bt,int ldb,const void*beta,void*C,hipDataType ct,int ldc,hipblasComputeType_t compute,hipblasGemmAlgo_t algo){
 if(!getenv("STRATA_GFX803_PORTABLE_GEMM")){using F=decltype(&hipblasGemmEx_v2);return ((F)dlsym(RTLD_NEXT,"hipblasGemmEx_v2"))(h,ta,tb,m,n,k,alpha,A,at,lda,B,bt,ldb,beta,C,ct,ldc,compute,algo);}
 if(compute!=HIPBLAS_COMPUTE_32F && compute!=HIPBLAS_COMPUTE_32F_PEDANTIC)return HIPBLAS_STATUS_NOT_SUPPORTED;
 auto dtype=[](hipDataType t){return t==HIP_R_32F?HIPBLAS_R_32F:t==HIP_R_16F?HIPBLAS_R_16F:t==HIP_R_16BF?HIPBLAS_R_16B:(hipblasDatatype_t)-1;};
 return launch(h,ta,tb,m,n,k,(const float*)alpha,A,dtype(at),lda,B,dtype(bt),ldb,(const float*)beta,C,dtype(ct),ldc);
}