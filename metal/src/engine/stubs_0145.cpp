// metal/src/engine/stubs_0145.cpp - the kernel-library entry points the 0.1.45 sources added and Metal does not implement yet.
// Same job and shape as stubs.cpp (each stops the engine with its name, metal/src/engine/missing.cpp). Written from the linker's
// undefined-symbol report because tools/gen_stubs.py reads an older clang AST dump format than macOS 27's clang prints.
// A symbol that gets a Metal implementation is deleted from here. fused_gr_persist_init / fused_gr_read_persist / f16_range_read /
// gemm_f16_range_read are opt-in features of the HIP and Turing builds: off on Metal, so they answer "nothing to do" instead of stopping the engine.

#include "speedy/kernels/bf16_bits.hpp"
#include "speedy/kernels/bf16_gemv.hpp"
#include "speedy/kernels/cvec.hpp"
#include "speedy/kernels/dequant_bf16.hpp"
#include "speedy/kernels/dequant_s2.hpp"
#include "speedy/kernels/elementwise.hpp"
#include "speedy/kernels/f16_bits.hpp"
#include "speedy/kernels/fused_gdn.hpp"
#include "speedy/kernels/fused_gr.hpp"
#include "speedy/kernels/gdn.hpp"
#include "speedy/kernels/gfx_arch.hpp"
#include "speedy/kernels/gr.hpp"
#include "speedy/kernels/iq_kernels.hpp"
#include "speedy/kernels/kv_q4.hpp"
#include "speedy/kernels/kv_q8.hpp"
#include "speedy/kernels/kv_stream.hpp"
#include "speedy/kernels/mrope.hpp"
#include "speedy/kernels/native_flash_attn.hpp"
#include "speedy/kernels/native_gdn.hpp"
#include "speedy/kernels/native_gdn_preprocess.hpp"
#include "speedy/kernels/native_gr_norm.hpp"
#include "speedy/kernels/native_gr_postops.hpp"
#include "speedy/kernels/native_mmvq.hpp"
#include "speedy/kernels/native_moe.hpp"
#include "speedy/kernels/native_ple_postops.hpp"
#include "speedy/kernels/native_qsa.hpp"
#include "speedy/kernels/native_qsa_indexer.hpp"
#include "speedy/kernels/native_qsa_score.hpp"
#include "speedy/kernels/native_rope.hpp"
#include "speedy/kernels/native_router.hpp"
#include "speedy/kernels/ngram.hpp"
#include "speedy/kernels/pdl.hpp"
#include "speedy/kernels/ple.hpp"
#include "speedy/kernels/qsa.hpp"
#include "speedy/kernels/qsa_decode_attn.hpp"
#include "speedy/kernels/qsa_prompt_attn.hpp"
#include "speedy/kernels/qsa_select.hpp"
#include "speedy/kernels/quantize_act.hpp"
#include "speedy/kernels/rope.hpp"
#include "speedy/kernels/rope_scaling.hpp"
#include "speedy/kernels/route_prior.hpp"
#include "speedy/kernels/router_top10.hpp"
#include "speedy/kernels/s2_expert_grouped.hpp"
#include "speedy/kernels/s2_gemv.hpp"
#include "speedy/kernels/s2_gemv_q8.hpp"
#include "speedy/kernels/s_gemv.hpp"
#include "speedy/kernels/sampler.hpp"
#include "speedy/kernels/shared_expert.hpp"
#include "speedy/kernels/verify_kernels.hpp"
#include "speedy/kernels/cpu/expert.hpp"
#include "speedy/kernels/cpu/expert_layout.hpp"
#include "speedy/kernels/cpu/iq_avx1.hpp"
#include "speedy/kernels/cpu/iq_avx2.hpp"
#include "speedy/kernels/cpu/iq_avx512.hpp"
#include "speedy/kernels/cpu/kq_avx1.hpp"
#include "speedy/kernels/cpu/kq_avx2.hpp"
#include "speedy/kernels/cpu/native_expert.hpp"
#include "speedy/kernels/cpu/pool.hpp"
#include "speedy/prefill/gemm.hpp"
#include "speedy/prefill/kernels.hpp"
#include "speedy/prefill/moe_fused.hpp"
#include "speedy/prefill/moe_fused_iq.hpp"
#include "speedy/prefill/moe_mmq.hpp"
#include "speedy/prefill/prefill.hpp"
#include "speedy/prefill/share_rules.hpp"
#include "speedy/prefill/xmx_moe.hpp"
#include "speedy/core/arch_defaults.hpp"
#include "speedy/core/batch_rows.hpp"
#include "speedy/core/conversation_buffer.hpp"
#include "speedy/core/conversation_cache.hpp"
#include "speedy/core/conversation_file.hpp"
#include "speedy/core/conversation_memory.hpp"
#include "speedy/core/conversation_snapshot.hpp"
#include "speedy/core/coupled_draft.hpp"
#include "speedy/core/device.hpp"
#include "speedy/core/dma_batch.hpp"
#include "speedy/core/emulate.hpp"
#include "speedy/core/exchange_storage.hpp"
#include "speedy/core/expert_cache.hpp"
#include "speedy/core/expert_source.hpp"
#include "speedy/core/foresight_swap.hpp"
#include "speedy/core/graph.hpp"
#include "speedy/core/hit_hook.hpp"
#include "speedy/core/layer.hpp"
#include "speedy/core/layout.hpp"
#include "speedy/core/logit_bias.hpp"
#include "speedy/core/mtp.hpp"
#include "speedy/core/native_dense.hpp"
#include "speedy/core/native_head.hpp"
#include "speedy/core/on_device.hpp"
#include "speedy/core/peer_experts.hpp"
#include "speedy/core/pinned.hpp"
#include "speedy/core/pinned_ring.hpp"
#include "speedy/core/progress.hpp"
#include "speedy/core/remote_expert_opt.hpp"
#include "speedy/core/remote_experts.hpp"
#include "speedy/core/session.hpp"
#include "speedy/core/session_save_reclaim.hpp"
#include "speedy/core/spec_prob.hpp"
#include "speedy/core/verify.hpp"
#include "speedy/core/vmm.hpp"
#include "speedy/core/weights.hpp"
#include "speedy/platform/aux_cpus.hpp"
#include "speedy/platform/direct_file.hpp"
#include "speedy/platform/host_limits.hpp"
#include "speedy/platform/memory.hpp"
#include "speedy/ngram/ple_reader.hpp"
#include "speedy/spec/controller.hpp"
#include "speedy/spec/draft_policy.hpp"
#include "speedy/spec/draft_source.hpp"
#include "speedy/spec/suffix_drafter.hpp"
#include <type_traits>

#include <type_traits>

namespace speedy::metal_engine { void missing(const char* name); }

namespace speedy::kernels { void copy_rows_from_mapped_after(unsigned int const* p0, unsigned int p1, float* p2, float const* p3, long long p4, long long p5, int const* p6, int const* p7, void* p8) { speedy::metal_engine::missing("speedy::kernels::copy_rows_from_mapped_after"); } }
namespace speedy::kernels::cpu { void iq256_gu_rows_exact_one(int p0, unsigned char const* p1, unsigned long p2, unsigned long p3, int p4, void const* p5, float* p6, int p7, int p8) { speedy::metal_engine::missing("speedy::kernels::cpu::iq256_gu_rows_exact_one"); } }
namespace speedy::kernels { void fused_gr_persist_init() {  } }
namespace speedy::kernels { bool fused_gr_read_persist(speedy::kernels::FusedGrArgs const* p0, int p1, void* p2) {  return false; } }
namespace speedy::kernels { void gdn_step_norm_groups(speedy::kernels::GdnGroups const& p0, float const* p1, int p2, float const* p3, float const* p4, float const* p5, float const* p6, float p7, float* p8, int p9, int p10, bool p11, void* p12) { speedy::metal_engine::missing("speedy::kernels::gdn_step_norm_groups"); } }
namespace speedy::kernels { void handoff_publish(float* p0, float const* p1, long long p2, float const* p3, long long p4, float const* p5, long long p6, unsigned int* p7, unsigned int* p8, void* p9, unsigned int const* p10) { speedy::metal_engine::missing("speedy::kernels::handoff_publish"); } }
namespace speedy::kernels { void hc_q8_to_bf16(void const* p0, float const* p1, unsigned short* p2, long long p3, void* p4) { speedy::metal_engine::missing("speedy::kernels::hc_q8_to_bf16"); } }
namespace speedy::kernels { void native_quantize_q8_1_il(float const* p0, void* p1, void* p2, int p3, int p4, void* p5) { speedy::metal_engine::missing("speedy::kernels::native_quantize_q8_1_il"); } }
namespace speedy::kernels { void qsa_block_scores_rows(speedy::kernels::QsaScoreRows const& p0, float const* p1, int const* p2, long long p3, long long p4, speedy::kernels::QsaShapes const& p5, float* p6, void* p7) { speedy::metal_engine::missing("speedy::kernels::qsa_block_scores_rows"); } }
namespace speedy::kernels { void qsa_decode_attn_batch_rows(float const* p0, speedy::kernels::QsaAttnPoolsRows const& p1, int const* p2, int const* p3, long long p4, speedy::kernels::QsaShapes const& p5, float* p6, float* p7, long long p8, void* p9) { speedy::metal_engine::missing("speedy::kernels::qsa_decode_attn_batch_rows"); } }
namespace speedy::kernels { bool qsa_decode_attn_split(float const* p0, speedy::kernels::QsaAttnPools const& p1, int const* p2, int const* p3, long long p4, speedy::kernels::QsaShapes const& p5, float* p6, unsigned long long p7, float* p8, long long p9, void* p10) { speedy::metal_engine::missing("speedy::kernels::qsa_decode_attn_split"); return {}; } }
namespace speedy::kernels { void res_patch(int* p0, int const* p1, int p2, void* p3) { speedy::metal_engine::missing("speedy::kernels::res_patch"); } }
namespace speedy::kernels { void wait_copy_i32_from_mapped(unsigned int const* p0, unsigned int p1, int* p2, int const* p3, long long p4, void* p5) { speedy::metal_engine::missing("speedy::kernels::wait_copy_i32_from_mapped"); } }
namespace speedy::kernels { void wait_flag_ge_stamped(unsigned int const* p0, unsigned int p1, unsigned long long* p2, unsigned long long* p3, void* p4) { speedy::metal_engine::missing("speedy::kernels::wait_flag_ge_stamped"); } }
namespace speedy::kernels { void wait_handoff(unsigned int const* p0, unsigned int p1, unsigned int* p2, unsigned long long p3, void* p4) { speedy::metal_engine::missing("speedy::kernels::wait_handoff"); } }
namespace speedy::prefill { void moe_scatter_add(float const* p0, int const* p1, int const* p2, int const* p3, float const* p4, long long p5, float* p6, void* p7) { speedy::metal_engine::missing("speedy::prefill::moe_scatter_add"); } }
namespace speedy::prefill { void moe_shared_init(float const* p0, float const* p1, float* p2, long long p3, void* p4) { speedy::metal_engine::missing("speedy::prefill::moe_shared_init"); } }
namespace speedy::prefill { bool f16_range_read(float& p0, unsigned long long& p1, bool p2) {  return false; } }
namespace speedy::prefill { bool gemm_f16_range_read(float* p0, unsigned long long* p1, bool p2) {  return false; } }
namespace speedy::prefill { void gr_norm(float const* p0, float const* p1, float p2, float* p3, unsigned short* p4, long long p5, void* p6, unsigned short* p7, bool p8) { speedy::metal_engine::missing("speedy::prefill::gr_norm"); } }
namespace speedy::prefill { void gr_norm_rs(float const* p0, float const* p1, float p2, float* p3, unsigned short* p4, long long p5, void* p6, unsigned short* p7, long long p8, bool p9) { speedy::metal_engine::missing("speedy::prefill::gr_norm_rs"); } }
namespace speedy::prefill { void gr_write_cvec_norm_rs(float* p0, float const* p1, float const* p2, long long p3, float const* p4, float const* p5, int const* p6, int p7, float const* p8, float p9, float* p10, unsigned short* p11, long long p12, void* p13, unsigned short* p14, long long p15, bool p16) { speedy::metal_engine::missing("speedy::prefill::gr_write_cvec_norm_rs"); } }
namespace speedy::prefill { void gr_write_norm_rs(float* p0, float const* p1, float const* p2, long long p3, float const* p4, float p5, float* p6, unsigned short* p7, long long p8, void* p9, unsigned short* p10, long long p11, bool p12) { speedy::metal_engine::missing("speedy::prefill::gr_write_norm_rs"); } }
// pf_wmma (SPEEDY_PF_WMMA=1, Volta prompt experts) is CUDA only; the prefill code of 148/149 references it, so the Metal link needs the entry point. Off on Metal: "not launched".
namespace speedy::kernels { bool gemm_iq_f16_grouped(int p0, void const* p1, unsigned long p2, int p3, int p4, void const* p5, int p6, int const* p7, int p8, int p9, float* p10, int p11, void* p12) { return false; } }
// SPEEDY_Q8_SM60 (Pascal GP100, opt-in): a no-op on Metal; NativeHead::load()/unload() call these for a Q8_0 head, so they must exist and answer "nothing packed".
namespace speedy::kernels { bool native_q8_0_sm60_pack(void const* p0, int p1, int p2, char const* p3) { return false; } }
namespace speedy::kernels { void native_q8_0_sm60_release(void const* p0) { } }
// the MTP drafter's SPEEDY_MTP_Q8_SM60 packing (mtp.cpp): nothing packed on Metal
namespace speedy::kernels { bool native_q8_0_sm60_pack_quiet(void const* p0, int p1, int p2, char const* p3) { return false; } }
namespace speedy::kernels { bool native_q8_0_sm60_pack_in_place(void* p0, int p1, int p2, char const* p3) { return false; } }
// SPEEDY_SELECT_LONG (verify.cpp's long-context decode select): CUDA only; never reached on Metal (no scratch asked for)
namespace speedy::kernels { long long qsa_topk_multi_scratch_ints(long long p0) { return 0; } }
namespace speedy::kernels { void qsa_block_topk_long(float const* p0, int const* p1, long long p2, long long p3, long long p4, speedy::kernels::QsaShapes const& p5, int* p6, void* p7, long long p8, int* p9) { speedy::metal_engine::missing("speedy::kernels::qsa_block_topk_long"); } }
namespace speedy::kernels { void qsa_block_scores_long(float const* p0, float const* p1, float const* p2, int const* p3, long long p4, long long p5, speedy::kernels::QsaShapes const& p6, float* p7, void* p8, long long p9) { speedy::metal_engine::missing("speedy::kernels::qsa_block_scores_long"); } }
// only reached with pf_wmma (off on Metal)
namespace speedy::prefill { void swiglu_split_f16(float const* p0, unsigned short* p1, long long p2, int p3, bool p4, void* p5) { } }
// SPEEDY_PLE_COMPACT (opt-in, CUDA / HIP prompt path): prefill.cpp references it; the Metal prompt runs through its window and never reaches it.
namespace speedy::kernels { void ple_iq4nl_dequant(const uint8_t* p0, int64_t p1, float* p2, void* p3) { speedy::metal_engine::missing("speedy::kernels::ple_iq4nl_dequant"); } }
// SPEEDY_DEQUANT_SIDE (opt-in, CUDA only): off on Metal; the prompt path takes no second scratch and set_dequant_side(nullptr) keeps the serial form.
namespace speedy::prefill { bool gemm_dequant_side() { return false; } }
auto speedy::prefill::Gemm::set_dequant_side(uint16_t* p0, std::string& p1) -> bool { if (p0 == nullptr) return true; speedy::metal_engine::missing("speedy::prefill::Gemm::set_dequant_side"); return false; }
