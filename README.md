# gfx1010 (Navi 10) packed dot-product probe

A minimal, dependency-light experiment that tests whether an AMD Navi 10 GPU
(`gfx1010`, e.g. Radeon RX 5700/5700 XT) actually executes the packed
dot-product instructions (`v_dot2_*`, `v_dot4_*`, `v_dot8_*`) that its LLVM
target does not expose.

**Result: no.** On the tested Navi 10, all seven instructions produce `0`
instead of the documented dot product, across every data width (16/8/4-bit) and
both signedness. This is consistent with the opcodes decoding to an undefined
(zero-writing) operation on `gfx1010`, i.e. the feature is absent from the
silicon rather than merely hidden by the compiler.

---

## Attribution

This work was substantially produced with the assistance of an AI coding and
research assistant. The assistant performed the background research, wrote the
kernel assembly, the HSA launcher and the test suite, and drafted this
documentation. The human author's contribution was the original motivation —
identifying the ambiguous public information and deciding to test the hypothesis
on real hardware — followed by running and interpreting the experiments.

The results themselves are not AI-generated: they were produced by executing
the code on a physical Navi 10 GPU.

---

## The open question

Navi 10, Navi 12 and Navi 14 are all RDNA1 and share the same `gfx10.1` IP.
Yet the LLVM target tables expose the packed dot-product feature set only for
Navi 12 (`gfx1011`) and Navi 14 (`gfx1012`), not Navi 10 (`gfx1010`):

- [LLVM AMDGPU target and product mapping](https://llvm.org/docs/AMDGPUUsage.html)
- [LLVM patch adding the dot features to gfx1011/gfx1012 (D63307)](https://reviews.llvm.org/D63307)
- [AMD/LLVM: instructions specific to gfx1011 and gfx1012](https://rocm.docs.amd.com/projects/llvm-project/en/docs-6.2.1/LLVM/llvm/html/AMDGPU/AMDGPUAsmGFX1011.html)
- [Mesa capability detection](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/4cfe08e583893bed58879450d98d8627be78868f/src/amd/common/ac_gpu_info.c) — `has_accelerated_dot_product` explicitly excludes `CHIP_NAVI10` and includes `CHIP_VEGA20`.

This left an ambiguity: are the dot instructions **physically absent** from
Navi 10, or merely **not exposed by the compiler** (present in silicon but
software-gated)?

Some public work hinted at the latter:

- [ROCm/composable_kernel discussion #2411](https://github.com/ROCm/composable_kernel/discussions/2411) — an attempt to enable `gfx1030` features on `gfx1010`. The author patched LLVM and got kernels to *submit*, but never demonstrated numerical correctness.
- [llama.cpp PR #29427](https://github.com/ggml-org/llama.cpp/pull/29427) — a direct test showing native dot instructions work correctly on Navi 14 (`gfx1012`), the sibling architecture.

This repository closes the question for Navi 10 by bypassing the compiler gate
entirely and running the raw instruction encodings on the hardware.

## Method

Instead of relying on `__builtin_amdgcn_fdot2`/`sdot4` (which the `gfx1010`
compiler target refuses to emit), the kernels contain the **exact instruction
bytes** documented for `gfx1011`/`gfx1012`, written directly into the assembly:

```
v_dot2_f32_f16 v0, v1, v2, v3    →  bytes 00 40 13 CC 01 05 0E 1C
v_dot2_i32_i16 v0, v1, v2, v3    →  bytes 00 40 14 CC 01 05 0E 1C
v_dot2_u32_u16 v0, v1, v2, v3    →  bytes 00 40 15 CC 01 05 0E 1C
v_dot4_i32_i8  v0, v1, v2, v3    →  bytes 00 40 16 CC 01 05 0E 1C
v_dot4_u32_u8  v0, v1, v2, v3    →  bytes 00 40 17 CC 01 05 0E 1C
v_dot8_i32_i4  v0, v1, v2, v3    →  bytes 00 40 18 CC 01 05 0E 1C
v_dot8_u32_u4  v0, v1, v2, v3    →  bytes 00 40 19 CC 01 05 0E 1C
```

A tiny host launcher loads the code object through the raw HSA runtime (ROCr —
no HIP, no device libraries), dispatches one work-item per vector, and compares
the result against a CPU reference. Two safeguards distinguish "the instruction
did nothing" from "the instruction wrote zero": the destination register is
pre-initialised to a marker value (`0x13579bdf`), and the output sits in guarded
memory.

## Result

On a physical Navi 10 (`gfx1010`, chip id `0x731f`), every dot instruction
returned `0`, while the supported-integer control kernel returned the correct
result:

| Probe | Instruction | Expected | Observed |
|---|---|---|---|
| `baseline` | `v_add_nc_u32` | `6` | `6` |
| `dot2_f16` | `v_dot2_f32_f16` | `24.0` (`41c00000`) | `0` |
| `dot2_i16` | `v_dot2_i32_i16` | `40` | `0` |
| `dot2_u16` | `v_dot2_u32_u16` | `24` | `0` |
| `dot4_i8` | `v_dot4_i32_i8` | `-59` (`ffffffc5`) | `0` |
| `dot4_u8` | `v_dot4_u32_u8` | `71` | `0` |
| `dot8_i4` | `v_dot8_i32_i4` | `205` | `0` |
| `dot8_u4` | `v_dot8_u32_u4` | `205` | `0` |

Observations:

- None of the seven instructions faulted or hung; every kernel completed and
  stored a result.
- In every case the destination became `0`, not the pre-set marker
  `0x13579bdf`. A plain "destination left unchanged" therefore does not explain
  the behavior; the opcodes appear to write zero.
- The memory guards remained intact, so the results are not wild writes.
- The `baseline` path is correct, so dispatch, readback, and the compare logic
  are sound.

## Documented capabilities

The distinction concerns particular packed arithmetic instructions, not the
entire instruction set. Navi 10 supports packed FP16 arithmetic, but is not a
documented target for the following dot-product instructions:

| Instruction | Operation |
|---|---|
| `v_dot2_f32_f16` | Two FP16 products accumulated into FP32 |
| `v_dot2_i32_i16` | Two signed INT16 products accumulated into INT32 |
| `v_dot2_u32_u16` | Two unsigned INT16 products accumulated into UINT32 |
| `v_dot4_i32_i8` | Four signed INT8 products accumulated into INT32 |
| `v_dot4_u32_u8` | Four unsigned INT8 products accumulated into UINT32 |
| `v_dot8_i32_i4` | Eight signed INT4 products accumulated into INT32 |
| `v_dot8_u32_u4` | Eight unsigned INT4 products accumulated into UINT32 |

Across the RDNA/GCN family, native support follows the compiler targets:

| GPU / silicon | Architecture | LLVM target | Native packed dot-product instructions |
|---|---|---|---|
| RX 5700 / RX 5700 XT, Navi 10 | RDNA1 | `gfx1010` | Not supported by documented ISA/compiler |
| Navi 12 | RDNA1 | `gfx1011` | Supported |
| RX 5500 / RX 5500 XT, Navi 14 | RDNA1 | `gfx1012` | Supported |
| Radeon VII / Instinct MI50 / MI60, Vega 20 | GCN | `gfx906` | Supported |
| RX 6800 / 6800 XT / 6900 XT, Navi 21 | RDNA2 | `gfx1030` | Supported |

## Compiler history

Both RDNA1 target-definition patches were authored by Stanislav Mekhanoshin
(`rampitec`) and accepted by `kzhuravl` (Konstantin Zhuravlyov):

| Date | Target | Review | Original revision |
|---|---|---|---|
| 2019-04-23 (submitted); 2019-04-24 (committed) | `gfx1010` | [D61041](https://reviews.llvm.org/D61041) | r359113 |
| 2019-06-13 | `gfx1011`, `gfx1012` | [D63307](https://reviews.llvm.org/D63307) | r363344 |

The June patch assigns `FeatureDLInsts`, `FeatureDot1Insts`, `FeatureDot2Insts`,
`FeatureDot5Insts` and `FeatureDot6Insts` to the new target feature sets. These
are **not** assigned to the original `gfx1010` target. The review contains no
explanation of the physical reason for this difference.

- [Original gfx1010 Git commit](https://github.com/llvm/llvm-project/commit/cee607e4144e)
- [Original gfx1011/gfx1012 Git commit](https://github.com/llvm/llvm-project/commit/c43e67bfffdb)

## Prior attempt: Waheedi's 2024 investigation

Primary source: [ROCm/composable_kernel discussion #2411 — Navi10 support](https://github.com/ROCm/composable_kernel/discussions/2411).

- **2024-01-04:** Gavin Zhao identifies `__builtin_amdgcn_fdot2` as unavailable for `gfx1010` under the normal compiler target.
- **2024-07-19:** Waheedi discusses `__builtin_amdgcn_fdot2` and `__builtin_amdgcn_sdot4`, linking to [LLVM's AMDGPU feature definitions](https://github.com/llvm/llvm-project/blob/8a79dc7e6f765f3f49c5dd9330fc0826d3362858/llvm/lib/Target/AMDGPU/AMDGPU.td#L1496).
- **2024-07-22:** He reports modifying LLVM to add `gfx1030` features to `gfx1010`. Tensile reports an assembler-capability mismatch; he modifies Tensile to ignore it.
- He also identifies `V_DOT2_F32_F16` and its VOP3P opcode `0x13` in LLVM's instruction definitions. Support for an encoding format does not establish support for all operations encoded within that format.

The accessible discussion contains no conclusive hardware execution or numerical
correctness test for either disputed instruction on Navi 10. A follow-up
[rocBLAS issue #1457](https://github.com/ROCm/rocBLAS/issues/1457) reports
successful kernel submission while debugging, but successful submission is not
proof of instruction completion or numerical correctness:

| Evidence | Status |
|---|---|
| LLVM feature modifications | Reported |
| Tensile capability-check bypass | Reported |
| GPU kernel submission | Logged |
| Native dot-product instructions present in submitted kernels | Not established |
| Correct native dot-product execution on Navi 10 | Not established |

## Subsequent software support

- [ROCm/composable_kernel PR #3220 — Add support for RDNA1 GPUs](https://github.com/ROCm/composable_kernel/pull/3220) (merged 2025-11-20) is upstream support in a GPU kernel library, not evidence of newly enabled Navi 10 instructions.
- [llama.cpp PR #29427 — enable gfx1012 native dot instructions](https://github.com/ggml-org/llama.cpp/pull/29427) reports a direct HIP test on a Radeon Pro 5500M (`gfx1012`), returning FP16 = 24.0 and INT8 = -59 — a correct native result on Navi 14, not Navi 10.

## Why this is not a software/firmware/VBIOS question

### The instruction set lives in the silicon

The packed dot-product instructions are decoded and executed by the shader
compute units — the hardware itself. That capability is fixed in silicon; no
board ROM or runtime firmware enables or disables it:

| Artifact | Role | Relevance to dot products |
|---|---|---|
| Card VBIOS (ATOMBIOS ROM) | Board initialization: display, clock, power and connector tables, run once at boot | None. It never programs the shader instruction decoder. |
| AMDGPU runtime firmware (MEC/ME/PFP/CE/RLC) | Command-processor microcode loaded by the driver | None for the arithmetic. The command processor schedules shaders; it does not decode them. |
| Shader kernel code | Instructions run by the compute units | This is where the disputed opcodes execute. |

The Linux GFX10 driver (`gfx_v10_0_init_microcode()`) requests named firmware
files for PFP, ME, CE and MEC and locates their payloads via firmware-header
offsets (`ucode_array_offset_bytes`); it does not derive command-processor
payloads from a board VBIOS. A VBIOS can carry other embedded firmware
components, but those govern board-level behavior, not shader instruction
availability.

### Driver register investigation

The Linux amdgpu driver and its gfx10 register headers were searched for any
software-configurable gate for the dot instructions (`gfx_v10_0.c`, `soc15.c`,
`amdgpu_gfx.c`/`.h`, `nv.c`, `gc_10_1_0_offset.h`/`gc_10_1_0_sh_mask.h`):

- **No register, fuse, or capability flag for dot products exists.** No `dot`,
  `vop3p`, `deep`, `packed`, `int8`, `int4`, `gemm`, `mma` or `sad` register
  appears in the gfx10 register headers. The only `dpfp`-named fields are
  `DPFP_RATE` (double-precision floating-point rate), unrelated to dot products.
- **The only fuse/efuse reads are compute-unit and shader-array harvesting**
  (`mmCC_GC_SHADER_ARRAY_CONFIG`, `mmCC_GC_SA_UNIT_DISABLE`), which differ only
  by CU count between Navi 10/12/14.
- **`struct amdgpu_gfx_config` has no dot-product field**, and the kernel never
  detects or exposes dot-product capability.
- **Capability is gated purely by chip ID in userspace**, not by any register
  read: LLVM's `FeatureDot*` are compile-time tables, and Mesa's
  `has_accelerated_dot_product` keys off the ASIC type.
- **Navi 10 vs Navi 12/14 golden-setting differences are orthogonal** (clock
  gating, debug, pipe-steer, cache config), with no dot-related entries.

### Firmware inspection

The GPU command processor uses a distinct instruction set from the shader
compute units, so searching firmware for shader opcode bytes cannot establish
whether the compute units implement those operations. The
[`ida-f32`](https://github.com/GabriWar/ida-f32) project decodes command-processor
(F32) microcode, not shader ISA.

Offline analysis of the installed `navi10_*.bin` firmware (PSP-signed, all
`gfx_firmware_header_v1_0`, IP 10.1) found no dot-product enable mechanism; the
microcode is command-processor code that manages dispatch and state, not shader
arithmetic. No firmware-controlled dot-product disable mechanism was identified.

## Requirements

### To build and run the offline checks (no GPU)

- A C++20 compiler, CMake ≥ 3.20, Python 3.
- LLVM with the AMDGPU backend, providing `llvm-mc`, `ld.lld`, `llvm-readobj`
  and `llvm-objdump` (tested with LLVM 21; Debian/Ubuntu name them with a
  `-21` suffix, which the build auto-detects).

### To run the hardware probes

- A physical AMD Navi 10 (`gfx1010`) GPU.
- The Linux `amdgpu` kernel driver with compute (KFD) support, and read/write
  access to `/dev/kfd` and the GPU's `/dev/dri/renderD*` node.
- ROCr — the HSA runtime (`libhsa-runtime64`) and headers. On Debian/Ubuntu this
  is `libhsa-runtime-dev` + `libhsa-runtime64-1` + `libhsakmt1`; on other
  systems it ships with ROCm.

## Building and running

### Step 1 — offline verification (any machine, no GPU)

```sh
cmake -S . -B build-offline -DBUILD_HSA_LAUNCHER=OFF
cmake --build build-offline
ctest --test-dir build-offline --output-on-failure
```

This assembles the kernels, links the code object, and checks the target,
descriptor/ABI fields, complete instruction sequences, and that each raw dot
encoding round-trips through the `gfx1012` assembler. It does not touch a GPU.

### Step 2 — hardware probes (Navi 10 + ROCr)

```sh
cmake -S . -B build   # add -DCMAKE_PREFIX_PATH=/opt/rocm if ROCr is installed there
cmake --build build
ctest --test-dir build --output-on-failure
```

Then run one opcode at a time. Each invocation first runs the supported
baseline and stops if it fails:

```sh
./build/probe ./build/kernels.hsaco dot4_i8   --allow-unsupported
./build/probe ./build/kernels.hsaco dot4_u8   --allow-unsupported
./build/probe ./build/kernels.hsaco dot8_i4   --allow-unsupported
./build/probe ./build/kernels.hsaco dot8_u4   --allow-unsupported
./build/probe ./build/kernels.hsaco dot2_f16  --allow-unsupported
./build/probe ./build/kernels.hsaco dot2_i16  --allow-unsupported
./build/probe ./build/kernels.hsaco dot2_u16  --allow-unsupported
```

Add `--suite` to run the fixed vectors plus 256 deterministic random vectors.
`--help` lists everything.

> These instructions are **not documented as supported on gfx1010**. They could
> in principle fault or hang the GPU (they did not on the card tested here).
> Run on hardware you are prepared to reset, with no important GPU work running.

## Testing a different GPU

The code object targets `gfx1010`, and the launcher requires exactly one
`gfx1010` agent. To use this as a positive control on a Navi 12/14 card, change
the target in `kernels.S` (`--gfx1010` → `--gfx1011`/`--gfx1012`), the
`-mcpu=` in `CMakeLists.txt`, and the agent-name check in `probe.cpp`.

## Repository layout

| Path | Purpose |
|---|---|
| `kernels.S` | Assembly: control kernel + seven dot kernels, HSA descriptors and metadata |
| `probe.cpp` | HSA launcher (load, dispatch, wait, compare) |
| `reference.hpp` | CPU reference + fixed/deterministic-random test vectors |
| `tests/` | Offline encoding/ABI verifier, CPU-reference self-test, CLI guard tests |
| `CMakeLists.txt` | Build and CTest wiring |

## Conclusions and caveats

1. The documented instruction-set difference between Navi 10 and Navi 12/14
   dates to the original 2019 LLVM target definitions.
2. Vega 20 and Navi 14 support packed dot-product operations that normal
   Navi 10 compiler targets do not expose.
3. Waheedi modified compiler and library capability checks, but the accessible
   reports do not establish native dot-product correctness on Navi 10.
4. A direct hardware probe (this repository) shows all seven packed dot-product
   instructions return `0` on Navi 10 rather than the correct result, regardless
   of width or signedness, while supported arithmetic is correct in the same
   harness.
5. No firmware, driver, or register-level mechanism that could enable these
   instructions was identified in the public software.
6. The underlying physical reason for the Navi 10 instruction-set difference is
   not established by the reviewed sources.

The result is specific to the tested device (`gfx1010`, chip id `0x731f`); it
does not by itself rule out revision differences or a fuse/undocumented
register. The encodings are verified against the `gfx1012` assembler but were
not run on documented-supported hardware; a `gfx1011`/`gfx1012` run would fully
isolate the result to Navi 10. This is a correctness probe only, not a
performance benchmark.

No claims about AMD's motives or undocumented silicon capabilities are made here.
