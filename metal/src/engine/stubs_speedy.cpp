// metal/src/engine/stubs_speedy.cpp - kernel entry points the Speedy host sources call and Metal does not implement
// (tensor parallel, RDNA and AVX-512 paths, newer verify helpers). Each stops the engine with its name; the capability
// queries answer "no" so their features stay off.

#include "speedy/kernels/cpu/iq_avx512.hpp"
#include "speedy/kernels/elementwise.hpp"
#include "speedy/kernels/fused_gr.hpp"
#include "speedy/kernels/megakernel.hpp"
#include "speedy/kernels/native_mmvq.hpp"
#include "speedy/kernels/native_moe.hpp"
#include "speedy/kernels/native_router.hpp"
#include "speedy/kernels/qsa_select.hpp"
#include "speedy/kernels/sampler.hpp"
#include "speedy/kernels/verify_kernels.hpp"
#include "speedy/prefill/kernels.hpp"
#include "speedy/prefill/prefill.hpp"

namespace speedy::metal_engine { void missing(const char* name); }

namespace speedy::kernels { void copy_rows_from_mapped(float* p0, float const* p1, long long p2, long long p3, int const* p4, int const* p5, void* p6, float const* p7, int const* p8) { speedy::metal_engine::missing("speedy::kernels::copy_rows_from_mapped"); } }
namespace speedy::kernels { void count_mismatch_f32(float const* p0, float const* p1, long long p2, unsigned int* p3, void* p4) { speedy::metal_engine::missing("speedy::kernels::count_mismatch_f32"); } }
namespace speedy::kernels::cpu { bool iq3s_1t_supported() noexcept { return {}; } }
namespace speedy::kernels::cpu { void iq3s_gu_rows_1t(unsigned char const* p0, unsigned long p1, unsigned long p2, int p3, void const* p4, float* p5, int p6, int p7) { speedy::metal_engine::missing("speedy::kernels::cpu::iq3s_gu_rows_1t"); } }
namespace speedy::kernels::cpu { bool iq3xxs_1t_supported() noexcept { return {}; } }
namespace speedy::kernels::cpu { void iq3xxs_gu_rows_1t(unsigned char const* p0, unsigned long p1, unsigned long p2, int p3, void const* p4, float* p5, int p6, int p7) { speedy::metal_engine::missing("speedy::kernels::cpu::iq3xxs_gu_rows_1t"); } }
namespace speedy::kernels { void head_argmax_combine(float const* p0, float const* p1, int p2, int* p3, unsigned int* p4, void* p5) { speedy::metal_engine::missing("speedy::kernels::head_argmax_combine"); } }
namespace speedy::kernels { void head_argmax_part(float const* p0, int p1, int p2, int p3, int p4, float* p5, void* p6) { speedy::metal_engine::missing("speedy::kernels::head_argmax_part"); } }
namespace speedy::kernels { void mk_gdn_dense(speedy::kernels::MkGdnArgs const& p0, int p1, void* p2) { speedy::metal_engine::missing("speedy::kernels::mk_gdn_dense"); } }
namespace speedy::kernels { void native_moe_combine_multi_cpu(float const* p0, float const* p1, int const* p2, int const* p3, float const* p4, float const* p5, float const* p6, float* p7, long long p8, int p9, void* p10, unsigned int const* p11, unsigned int p12) { speedy::metal_engine::missing("speedy::kernels::native_moe_combine_multi_cpu"); } }
namespace speedy::kernels { void native_moe_combine_multi_rows(float const* p0, int const* p1, int const* p2, float const* p3, float const* p4, float const* p5, float* p6, long long p7, long long p8, int p9, void* p10) { speedy::metal_engine::missing("speedy::kernels::native_moe_combine_multi_rows"); } }
namespace speedy::kernels { void native_router_top10_publish(float const* p0, int* p1, float* p2, int p3, float const* p4, long long p5, float* p6, int* p7, float* p8, unsigned int* p9, void* p10) { speedy::metal_engine::missing("speedy::kernels::native_router_top10_publish"); } }
namespace speedy::kernels { void native_router_top10_publish_res(float const* p0, int* p1, float* p2, int p3, float const* p4, int const* p5, int p6, long long p7, float* p8, int* p9, unsigned int* p10, void* p11) { speedy::metal_engine::missing("speedy::kernels::native_router_top10_publish_res"); } }
namespace speedy::kernels { void q80_mmvq_mapped(void const* p0, speedy::kernels::MkMat const& p1, void const* p2, float* p3, int p4, int p5, int p6, void* p7) { speedy::metal_engine::missing("speedy::kernels::q80_mmvq_mapped"); } }
namespace speedy::kernels { void qsa_topk_split_capture(bool p0) { } }
namespace speedy::kernels { bool rdna_gr_enabled() { return {}; } }
namespace speedy::kernels { bool rdna_mmvq_pair(int p0, void const* p1, void const* p2, void const* p3, float* p4, float* p5, int p6, int p7, int p8, int p9, void* p10) { return {}; } }
namespace speedy::kernels { bool rdna_r8_scratch_init(long long p0) { return {}; } }
namespace speedy::kernels { const uint16_t* rdna_r8_to_bf16(signed char const* p0, long long p1, long long p2, int p3, void* p4) { speedy::metal_engine::missing("speedy::kernels::rdna_r8_to_bf16"); return {}; } }
namespace speedy::kernels { void resident_plan(int const* p0, int p1, int p2, int const* p3, int p4, unsigned char const* p5, unsigned long long const* p6, long long p7, int* p8, long long p9, unsigned int* p10, unsigned int p11, void* p12, unsigned int* p13, bool p14) { speedy::metal_engine::missing("speedy::kernels::resident_plan"); } }
namespace speedy::kernels { bool sample_tokens_spec(float const* p0, int p1, int p2, int const* p3, int p4, speedy::kernels::SamplerParams const& p5, int const* p6, int const* p7, int p8, int* p9, void* p10) { return {}; } }
namespace speedy::kernels { void tp_exchange(float* p0, float* p1, float const* p2, unsigned int* p3, unsigned int const* p4, unsigned int const* p5, unsigned int p6, unsigned int p7, unsigned int* p8, long long p9, int p10, int p11, void* p12, bool p13) { speedy::metal_engine::missing("speedy::kernels::tp_exchange"); } }
namespace speedy::kernels { int tp_exchange_blocks(long long p0) { return {}; } }
namespace speedy::kernels { void tp_wait_epoch(unsigned int const* p0, unsigned int const* p1, unsigned int p2, void* p3) { speedy::metal_engine::missing("speedy::kernels::tp_wait_epoch"); } }
namespace speedy::kernels { void tp_window_begin(unsigned int* p0, unsigned int* p1, unsigned int const* p2, void* p3) { speedy::metal_engine::missing("speedy::kernels::tp_window_begin"); } }
namespace speedy::kernels { void wait_flag_copy_i32(unsigned int const* p0, unsigned int p1, int* p2, int const* p3, long long p4, void* p5) { speedy::metal_engine::missing("speedy::kernels::wait_flag_copy_i32"); } }
namespace speedy::prefill { bool gdn_conv_tp(float* p0, float const* p1, float const* p2, float* p3, long long p4, float p5, int p6, void* p7) { speedy::metal_engine::missing("speedy::prefill::gdn_conv_tp"); return {}; } }
namespace speedy::prefill { bool gdn_recurrence_tp(float* p0, float const* p1, float const* p2, float const* p3, float const* p4, float const* p5, float p6, float* p7, unsigned short* p8, long long p9, void* p10, long long p11, int p12) { speedy::metal_engine::missing("speedy::prefill::gdn_recurrence_tp"); return {}; } }
namespace speedy::prefill { bool gdn_recurrence_tp_ok(long long p0) { return {}; } }
namespace speedy::prefill { void help_remap(int const* p0, unsigned char const* p1, int p2, int* p3, long long p4, int p5, void* p6) { speedy::metal_engine::missing("speedy::prefill::help_remap"); } }
namespace speedy::prefill { void help_sum16(float const* p0, int const* p1, float const* p2, int const* p3, int p4, unsigned short* p5, long long p6, void* p7) { speedy::metal_engine::missing("speedy::prefill::help_sum16"); } }
namespace speedy::prefill { void moe_combine_help16(float const* p0, int const* p1, float const* p2, int const* p3, int p4, float const* p5, float const* p6, unsigned short const* p7, float* p8, long long p9, void* p10) { speedy::metal_engine::missing("speedy::prefill::moe_combine_help16"); } }
namespace speedy::prefill { void rms_rope_rows(float const* p0, long long p1, long long p2, float* p3, long long p4, float const* p5, long long p6, long long p7, long long p8, float p9, long long p10, speedy::kernels::RopeScaling const& p11, void* p12) { speedy::metal_engine::missing("speedy::prefill::rms_rope_rows"); } }
namespace speedy::prefill { void route_hist(int const* p0, long long p1, int* p2, long long p3, void* p4) { speedy::metal_engine::missing("speedy::prefill::route_hist"); } }
namespace speedy::prefill { void tp_gdn_merge(float* p0, float const* p1, long long p2, long long p3, int p4, void* p5) { speedy::metal_engine::missing("speedy::prefill::tp_gdn_merge"); } }
namespace speedy::prefill { void tp_y16_pack(unsigned short const* p0, long long p1, long long p2, int p3, unsigned short* p4, void* p5) { speedy::metal_engine::missing("speedy::prefill::tp_y16_pack"); } }
namespace speedy::prefill { void tp_y16_unpack(unsigned short const* p0, long long p1, int p2, unsigned short* p3, long long p4, void* p5) { speedy::metal_engine::missing("speedy::prefill::tp_y16_unpack"); } }

#include "speedy/prefill/gemm.hpp"
namespace speedy::prefill { bool Gemm::init(void* p0, long long p1, std::string& p2) { speedy::metal_engine::missing("speedy::prefill::Gemm::init"); return false; } }
