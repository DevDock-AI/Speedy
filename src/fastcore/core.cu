// Qwen3.8-Flash-Next worker: loading of one card's slice and the decode forward (see core.hpp).
#include <iomanip>
#include <numbers>
#include <numeric>
#include <cstdarg>
#include "speedy/fastcore/env.h"
#include "speedy/fastcore/log.h"
#include "speedy/fastcore/os.hpp"
#include "speedy/fastcore/drv_gate.h"
#define FC_FLASH_DEV_TU  // the one TU whose c_grp_bytes is set (core.hpp)
#include "speedy/fastcore/core.hpp"
#include "speedy/fastcore/pp_plan.h"
#include "speedy/fastcore/slot_policy.h"
#include "host_experts.hpp"
#include "speedy/fastcore/link_check.h"
#include "speedy/fastcore/lk_budget.h"
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cerrno>
#include <atomic>
#include <new>
#include <cstring>
#include "core_kernels.cuh"
#include "prompt_kernels.cuh"
#include "speedy/fastcore/kernels/watchdog.cuh"
#include "speedy/fastcore/gpu_diag.h"
#include "speedy/fastcore/host_mem.h"
#include "speedy/fastcore/host_pressure.h"
#include "speedy/fastcore/kernels/ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <sstream>
#include <thread>
#include <mutex>
#include <chrono>
#include <functional>
#include <deque>
#include <memory>
#include <condition_variable>
#include <cuda.h>
#include "speedy/fastcore/disk_tier.h"       // tier margin / floor
#include "speedy/fastcore/disk_tier_file.h"  // the group file
#include "speedy/fastcore/disk_tier_ram.h"   // the RAM tier's bookkeeping
#include "speedy/fastcore/disk_tier_gate.h"  // the gate's host side
#include "speedy/fastcore/disk_tier_io.h"    // the group file's reader pool
#include "speedy/fastcore/disk_tier_hint.h"  // reads ahead of the gates (lookahead, prefill ahead)
#include "speedy/fastcore/disk_tier_stage.h" // the staging ring request (state machine)
#include "speedy/fastcore/ngram_rowcache.h"  // n-gram rows of the disk tier
#include "speedy/fastcore/cold_groups.h"     // a layer's group map + cold list
#include "speedy/fastcore/kernels/kf4.hpp"   // kf codes and scales from a GGUF's blocks
#include <random>

// CUDA module loading EAGER, set when the library / fastcore is loaded (before the first CUDA call). With lazy loading
// the first launch of a kernel loads its module, and in the eager first batch of a graph key that load can wait while
// the device spins on a peer's flags whose card waits for this one: SPEEDY_FC_COMM=ce + pfsel deadlocked 2 of 2 runs at the
// base, 0 of 8 with EAGER (qfn_ce_eager_2026-10-27). A value set by the user is kept (CUDA_MODULE_LOADING=LAZY: off).
//
// The only environment write of this engine, here because no engine thread exists yet (the server keeps numpy's OpenBLAS
// pool from starting before this: server/app.py): setenv may realloc environ and a getenv on another thread then walks
// freed memory (issue #11). Any other setting is a variable. When CUDA is already up (torch for --vision), the write comes
// too late to change anything and other threads exist: skipped, the engine loads its kernels itself (preload_kernels).
//
// The GEMM autotuner picks per process by timing (choices and so the rounding differ between processes); the cost model's
// choice is as fast for the flash shapes (text 928 prefill 169.6 vs 169.7 ms) and the same in every process: off unless
// FC_GEMM_TUNE is set explicitly.
static void fc_process_env() {
    int nd = 0;  // the driver API does not start CUDA: NOT_INITIALIZED until someone has
    if (!env_set("CUDA_MODULE_LOADING") && cuDeviceGetCount(&nd) == CUDA_ERROR_NOT_INITIALIZED)
        fc_os::env_put("CUDA_MODULE_LOADING", "EAGER");  // empty = unset (env.h)
    gemm_tune_default(false);
}
// runs when the program is loaded, before main
static const int fc_process_env_init = (fc_process_env(), 0);

#include "card_core.cuh"
#include "split.cuh"
#include "card_memory.cuh"
#include "step_rows.cuh"
#include "load_tensors.cuh"

namespace speedy::fastcore { inline namespace FC_MODEL {
#include "weights_gguf.cuh"
#include "weights_load.cuh"
#include "state_alloc.cuh"
#include "vram_move.cuh"
#include "prompt_cold.cuh"
#include "step_host.cuh"
#include "cold.cuh"
#include "step_control.cuh"
#include "step_hc.cuh"
#include "step_gdn.cuh"
#include "step_attention.cuh"
#include "step_experts.cuh"
#include "step_ple.cuh"
#include "step_trunk.cuh"
#include "kernels_rules.cuh"
#include "logit_rules.cuh"
#include "step_head.cuh"
#include "head_capture.cuh"
#include "ngram_server.cuh"
#include "step_mtp.cuh"
#include "prompt.cuh"
#include "step_graph.cuh"
#include "step_inputs.cuh"
#include "step_launch.cuh"
#include "checks.cuh"
#include "stage_hop.cuh"
#include "state_kv.cuh"
#include "dflash2.cuh"
#include "card_impl.cuh"
}}  // namespace speedy::fastcore::FC_MODEL

#include "batch.cuh"
