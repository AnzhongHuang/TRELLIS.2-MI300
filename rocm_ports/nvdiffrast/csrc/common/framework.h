// Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
//
// NVIDIA CORPORATION and its licensors retain all intellectual property
// and proprietary rights in and to this software, related documentation
// and any modifications thereto.  Any use, reproduction, disclosure or
// distribution of this software and related documentation without an express
// license agreement from NVIDIA CORPORATION is strictly prohibited.

#pragma once

// Framework-specific macros to enable code sharing.

//------------------------------------------------------------------------
// PyTorch.

#ifdef NVDR_TORCH
#ifndef __HIPCC__
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <pybind11/numpy.h>
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
#ifndef NVDR_TORCH_HIP_COMPAT_DEFINED
#define NVDR_TORCH_HIP_COMPAT_DEFINED
namespace at::cuda {
inline bool check_device(at::ArrayRef<at::Tensor> tensors) {
    if (tensors.empty()) {
        return true;
    }
    const auto ref_device = tensors[0].device();
    for (const auto& tensor : tensors) {
        if (tensor.device() != ref_device) {
            return false;
        }
    }
    return true;
}
} // namespace at::cuda
#endif
#endif
#endif
#define NVDR_CHECK(COND, ERR) do { TORCH_CHECK(COND, ERR) } while(0)
#define NVDR_CHECK_CUDA_ERROR(CUDA_CALL) do { hipError_t err = CUDA_CALL; TORCH_CHECK(!err, "Cuda error: ", hipGetLastError(), "[", #CUDA_CALL, ";]"); } while(0)
#endif

//------------------------------------------------------------------------
