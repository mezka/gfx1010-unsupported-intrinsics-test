#!/usr/bin/env python3
"""Verify a linked kernels.hsaco with LLVM 21, entirely offline (stdlib only).

Build commands and the fixed launch ABI are documented in kernels.S.
Usage: python3 tests/verify_kernels.py kernels.hsaco
This checks encodings, not whether gfx1010 hardware implements the raw dots.
"""

import argparse
import re
import shutil
import struct
import subprocess


def find_tool(*candidates):
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit(f"FAIL: required LLVM tool not found (tried: {', '.join(candidates)})")


READOBJ = find_tool("llvm-readobj-21", "llvm-readobj")
OBJDUMP = find_tool("llvm-objdump-21", "llvm-objdump")
MC = find_tool("llvm-mc-21", "llvm-mc")


def require(condition, message):
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hsaco")
    args = parser.parse_args()
    info = subprocess.check_output(
        [READOBJ, "--file-headers", "--dyn-symbols", "--notes", args.hsaco],
        text=True,
    )
    for text in (
        "Format: elf64-amdgpu",
        "DataEncoding: LittleEndian",
        "OS/ABI: AMDGPU_HSA",
        "ABIVersion: 2",  # ELF ABI version 2 means HSA code object v4.
        "Type: SharedObject",
        "EF_AMDGPU_MACH_AMDGCN_GFX1010",
        "amdhsa.target:   amdgcn-amd-amdhsa--gfx1010",
    ):
        require(text in info, f"missing ELF/target property: {text}")

    names = ("baseline", "dot2_f16", "dot2_i16", "dot2_u16",
             "dot4_i8", "dot4_u8", "dot8_i4", "dot8_u4")
    symbols = {
        match[0]: match[1]
        for match in re.findall(r"Symbol \{\s+Name: (\S+)[^\n]*\n(.*?)\n  \}", info, re.S)
    }
    for name in names:
        for symbol, kind, size in ((name, "Function", 68), (name + ".kd", "Object", 64)):
            body = symbols.get(symbol, "")
            require(
                "Binding: Global" in body
                and f"Type: {kind}" in body
                and re.search(rf"Size: {size}\s", body)
                and "Section: Undefined" not in body,
                f"missing or incorrect dynamic symbol {symbol}",
            )
        require(re.search(rf"\.symbol:\s+{name}\.kd\s", info), f"metadata for {name}")

    rodata = subprocess.check_output(
        [OBJDUMP, "-s", "-j", ".rodata", args.hsaco], text=True
    )
    memory = {}
    for address, words in re.findall(
        r"^\s*([0-9a-f]+)\s+((?:[0-9a-f]{8} ){4})", rodata, re.M
    ):
        memory.update(enumerate(bytes.fromhex(words), int(address, 16)))
    for name in names:
        address = int(re.search(r"Value: (0x[0-9A-Fa-f]+)", symbols[name + ".kd"])[1], 16)
        entry = int(re.search(r"Value: (0x[0-9A-Fa-f]+)", symbols[name])[1], 16)
        require(all(address + i in memory for i in range(64)), f"descriptor bytes for {name}")
        descriptor = bytes(memory[address + i] for i in range(64))
        require(address % 64 == 0, f"descriptor alignment for {name}")
        require(struct.unpack_from("<III", descriptor) == (0, 0, 24), f"segment sizes for {name}")
        require(
            address + struct.unpack_from("<q", descriptor, 16)[0] == entry,
            f"descriptor entry offset for {name}",
        )
        require(struct.unpack_from("<I", descriptor, 44)[0] == 0, f"RSRC3 for {name}")
        # Resource allocation, FP rounding/denorm modes, and execution flags.
        require(struct.unpack_from("<I", descriptor, 48)[0] == 0xE0AF0000, f"RSRC1 for {name}")
        # RSRC2: two user SGPRs, no scratch, LDS or system SGPRs, only workitem X.
        require(struct.unpack_from("<I", descriptor, 52)[0] == 4, f"RSRC2 for {name}")
        # Kernel properties: kernarg pointer and wave32 only; no private buffer.
        require(struct.unpack_from("<H", descriptor, 56)[0] == 0x408, f"SGPR ABI/wave32 for {name}")

    for key, value in (
        ("kernarg_segment_size", 24),
        ("kernarg_segment_align", 8),
        ("group_segment_fixed_size", 0),
        ("private_segment_fixed_size", 0),
        ("wavefront_size", 32),
        ("sgpr_count", 8),
        ("vgpr_count", 5),
        ("max_flat_workgroup_size", 1),
    ):
        require(len(re.findall(rf"\.{key}:\s+{value}\s", info)) == len(names), f"metadata {key}")
    require(
        len(re.findall(r"\.reqd_workgroup_size:\s+- 1\s+- 1\s+- 1\s", info)) == len(names),
        "required workgroup dimensions",
    )

    disassembly = subprocess.check_output(
        [OBJDUMP, "-d", "--mcpu=gfx1012", args.hsaco], text=True
    )
    prefix = [
        "s_load_dwordx2 s[2:3], s[0:1], null",
        "s_load_dwordx4 s[4:7], s[0:1], 0x8",
        "s_waitcnt lgkmcnt(0)",
        "v_mov_b32_e32 v1, s4",
        "v_mov_b32_e32 v2, s5",
        "v_mov_b32_e32 v3, s6",
        "v_mov_b32_e32 v0, 0x13579bdf",
    ]
    suffix = [
        "v_mov_b32_e32 v4, 0",
        "global_store_dword v4, v0, s[2:3]",
        "s_waitcnt_vscnt null, 0x0",
        "s_endpgm",
    ]
    operations = {
        "baseline": ["v_add_nc_u32_e32 v0, v1, v2", "v_add_nc_u32_e32 v0, v0, v3"],
        "dot2_f16": ["v_dot2_f32_f16 v0, v1, v2, v3"],
        "dot2_i16": ["v_dot2_i32_i16 v0, v1, v2, v3"],
        "dot2_u16": ["v_dot2_u32_u16 v0, v1, v2, v3"],
        "dot4_i8": ["v_dot4_i32_i8 v0, v1, v2, v3"],
        "dot4_u8": ["v_dot4_u32_u8 v0, v1, v2, v3"],
        "dot8_i4": ["v_dot8_i32_i4 v0, v1, v2, v3"],
        "dot8_u4": ["v_dot8_u32_u4 v0, v1, v2, v3"],
    }
    raw_words = {
        "dot2_f16": 0xCC134000,
        "dot2_i16": 0xCC144000,
        "dot2_u16": 0xCC154000,
        "dot4_i8": 0xCC164000,
        "dot4_u8": 0xCC174000,
        "dot8_i4": 0xCC184000,
        "dot8_u4": 0xCC194000,
    }
    for name, operation in operations.items():
        match = re.search(rf"<{name}>:\n(.*?)(?=\n[0-9a-f]+ <|\Z)", disassembly, re.S)
        require(match is not None, f"disassembly for {name}")
        instructions = []
        code = bytearray()
        for line in match[1].splitlines():
            decoded = re.fullmatch(r"\s*(.*?)\s*// [0-9A-F]+: ([0-9A-F ]+)\s*", line)
            require(decoded is not None, f"undecoded instruction in {name}: {line}")
            instruction = " ".join(decoded[1].split())
            instructions.append(instruction)
            for word in decoded[2].split():
                code.extend(struct.pack("<I", int(word, 16)))
            if instruction == "s_endpgm":
                break  # Ignore inter-function alignment padding.
        require(instructions == prefix + operation + suffix, f"instruction sequence for {name}")
        if name != "baseline":
            require(code[40:48] == struct.pack("<II", raw_words[name], 0x1C0E0501),
                    f"raw words for {name}")

        # Reassemble every decoded instruction on the supported target and compare
        # its little-endian bytes to the words decoded from the final linked ELF.
        encoded = subprocess.check_output(
            [MC, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1012", "--show-encoding"],
            input="\n".join(instructions) + "\n",
            text=True,
        )
        roundtrip = bytes(
            int(byte, 16)
            for encoding in re.findall(r"encoding: \[([^\]]+)\]", encoded)
            for byte in encoding.split(",")
        )
        require(roundtrip == code, f"gfx1012 encoding round-trip for {name}")
        print(f"PASS: {name}: {len(code)} bytes, instruction sequence and encoding round-trip")
    print("PASS: gfx1010 HSA code object v4, exported symbols, descriptors and fixed ABI metadata")
    print("Offline only: no GPU execution or gfx1010 dot-support claim.")


if __name__ == "__main__":
    main()
