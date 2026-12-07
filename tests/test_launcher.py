"""CLI regression tests: every invocation must exit before hsa_init()."""
import subprocess
import sys

launcher = sys.argv[1]
cases = [
    (["--help"], 0, "Usage: probe"),
    ([], 1, "no dispatch by default"),
    (["missing.hsaco", "dot4_i8"], 1, "Dot dispatch requires --allow-unsupported"),
    (["missing.hsaco", "dot8_u4", "--suite"], 1, "Dot dispatch requires --allow-unsupported"),
    (["missing.hsaco", "unknown"], 1, "Unknown mode: unknown"),
    (["missing.hsaco", "dot2"], 1, "Unknown mode: dot2"),
    (["missing.hsaco", "baseline", "--typo"], 1, "Unknown option: --typo"),
]
for args, code, diagnostic in cases:
    result = subprocess.run([launcher, *args], capture_output=True, text=True, timeout=5)
    if result.returncode != code or diagnostic not in result.stdout + result.stderr:
        raise SystemExit(f"FAIL: {args}: {result.returncode}\n{result.stdout}{result.stderr}")
print("PASS: help, argument validation, and explicit unsupported-instruction gate")
