#pragma once
#if defined(STRATA_HIP_GFX906)
#define cudaDevP2PAttrNativeAtomicSupported hipDevP2PAttrNativeAtomicSupported
#define cudaDeviceGetP2PAttribute hipDeviceGetP2PAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#endif
