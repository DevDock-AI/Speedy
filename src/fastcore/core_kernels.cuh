#pragma once
// Flash-Next specific kernels (first version: correctness first, decode rows m <= MAXM processed together
// where rows are independent and sequentially where they are not: conv / recurrent state / indexer tail).
#include <cuda_fp8.h>
#include <cassert>

#include "speedy/fastcore/kernels/gemv_h16.cuh"
#ifndef FC_FLASH_DEV_TU
#define FC_FLASH_DEV_TU  // the device group size (core.hpp)
#endif
#include "speedy/fastcore/core.hpp"
#include "speedy/fastcore/kernels/watchdog.cuh"

#ifndef SPEEDY_FC_HCU_H16
#define SPEEDY_FC_HCU_H16 1  // prefill HC up: fp16-accumulate MMA per 64-k group (0: fp32 accumulate)
#endif
namespace speedy::fastcore { inline namespace FC_MODEL {
#include "kernels_embed.cuh"
#include "kernels_hc.cuh"
#include "kernels_ple.cuh"
#include "kernels_gdn.cuh"
#include "kernels_attention.cuh"
#include "kernels_experts.cuh"
#include "kernels_step.cuh"
#include "kernels_lookup.cuh"
#include "kernels_prompt.cuh"
}}  // namespace speedy::fastcore::FC_MODEL
