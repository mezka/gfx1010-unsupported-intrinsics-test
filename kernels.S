// Offline build (LLVM 21), from the repository root:
//   llvm-mc-21 -triple=amdgcn-amd-amdhsa -mcpu=gfx1010 --amdhsa-code-object-version=4 -filetype=obj kernels.S -o kernels.o
//   ld.lld-21 -shared kernels.o -o kernels.hsaco
//   llvm-readobj-21 --file-headers --symbols --notes kernels.hsaco
//   llvm-objdump-21 -d --mcpu=gfx1012 kernels.hsaco
//   python3 tests/verify_kernels.py kernels.hsaco
//
// ABI: alignas(8) { uint64_t output; uint32_t a, b, c, padding; }, size 24.
// Dispatch exactly one workitem: grid = workgroup = (1, 1, 1), wave32.
// output addresses one uint32_t. Kernels store one 32-bit result.
//
// baseline: a + b + c modulo 2^32 (supported integer addition).
// dot2_f16: two FP16 products + FP32 c, storing FP32 result bits.
// dot2_i16: two signed   INT16 products + signed   INT32 accumulator.
// dot2_u16: two unsigned INT16 products + unsigned INT32 accumulator.
// dot4_i8 : four signed   INT8  products + signed   INT32 accumulator.
// dot4_u8 : four unsigned INT8  products + unsigned INT32 accumulator.
// dot8_i4 : eight signed  INT4  products + signed   INT32 accumulator.
// dot8_u4 : eight unsigned INT4 products + unsigned INT32 accumulator.
//
// The packed dot instructions are NOT documented as supported on gfx1010.
// Their encodings are documented for gfx1011/gfx1012 and reproduced verbatim.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1010"

.macro kernel name, dot_word=0
  .text
  .globl \name
  .protected \name
  .p2align 8
  .type \name,@function
\name:
  // Only the kernarg pointer is enabled: s[0:1], NOT s[4:5].
  // s[2:3] = output; s[4:7] = a, b, c, padding. No scratch or LDS.
  s_load_dwordx2 s[2:3], s[0:1], 0x0
  s_load_dwordx4 s[4:7], s[0:1], 0x8
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v1, s4
  v_mov_b32_e32 v2, s5
  v_mov_b32_e32 v3, s6
  // Distinguish a destination left unchanged from a computed zero.
  // The baseline must overwrite the same marker with its supported arithmetic.
  v_mov_b32_e32 v0, 0x13579bdf
  .if \dot_word
    // Fixed encoding: destination v0, sources v1, v2, v3; no clamp/negate.
    .long \dot_word, 0x1c0e0501
  .else
    v_add_nc_u32_e32 v0, v1, v2
    v_add_nc_u32_e32 v0, v0, v3
  .endif
  v_mov_b32_e32 v4, 0
  global_store_dword v4, v0, s[2:3]
  // GFX10 vector stores use vscnt, not vmcnt.
  s_waitcnt_vscnt null, 0
  s_endpgm
  .size \name, .-\name

  .section .rodata,"a",@progbits
  .p2align 6
  .amdhsa_kernel \name
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 24
    .amdhsa_user_sgpr_private_segment_buffer 0
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_private_segment_wavefront_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 0
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 5
    .amdhsa_next_free_sgpr 8
    .amdhsa_reserve_vcc 0
    .amdhsa_float_round_mode_32 0
    .amdhsa_float_round_mode_16_64 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
  .end_amdhsa_kernel
.endm

kernel baseline
kernel dot2_f16, 0xcc134000
kernel dot2_i16, 0xcc144000
kernel dot2_u16, 0xcc154000
kernel dot4_i8,  0xcc164000
kernel dot4_u8,  0xcc174000
kernel dot8_i4,  0xcc184000
kernel dot8_u4,  0xcc194000

.amdgpu_metadata
---
amdhsa.version: [1, 1]
amdhsa.target: amdgcn-amd-amdhsa--gfx1010
amdhsa.kernels:
  - .name: baseline
    .symbol: baseline.kd
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 5
    .max_flat_workgroup_size: 1
    .reqd_workgroup_size: [1, 1, 1]
  - .name: dot2_f16
    .symbol: dot2_f16.kd
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 5
    .max_flat_workgroup_size: 1
    .reqd_workgroup_size: [1, 1, 1]
  - .name: dot2_i16
    .symbol: dot2_i16.kd
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 5
    .max_flat_workgroup_size: 1
    .reqd_workgroup_size: [1, 1, 1]
  - .name: dot2_u16
    .symbol: dot2_u16.kd
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 5
    .max_flat_workgroup_size: 1
    .reqd_workgroup_size: [1, 1, 1]
  - .name: dot4_i8
    .symbol: dot4_i8.kd
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 5
    .max_flat_workgroup_size: 1
    .reqd_workgroup_size: [1, 1, 1]
  - .name: dot4_u8
    .symbol: dot4_u8.kd
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 5
    .max_flat_workgroup_size: 1
    .reqd_workgroup_size: [1, 1, 1]
  - .name: dot8_i4
    .symbol: dot8_i4.kd
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 5
    .max_flat_workgroup_size: 1
    .reqd_workgroup_size: [1, 1, 1]
  - .name: dot8_u4
    .symbol: dot8_u4.kd
    .kernarg_segment_size: 24
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 5
    .max_flat_workgroup_size: 1
    .reqd_workgroup_size: [1, 1, 1]
...
.end_amdgpu_metadata

.section .note.GNU-stack,"",@progbits
