"""Ensure a modified FP rounding mode cannot pass offline descriptor checks."""
import subprocess
from unittest.mock import patch

import verify_kernels

original = subprocess.check_output


def changed_descriptor(command, **kwargs):
    output = original(command, **kwargs)
    if "-j" in command and ".rodata" in command:
        if output.count("0000afe0") != 8:
            raise SystemExit("FAIL: did not find all eight RSRC1 words to mutate")
        output = output.replace("0000afe0", "0020afe0")
    return output


with patch.object(subprocess, "check_output", side_effect=changed_descriptor):
    try:
        verify_kernels.main()
    except SystemExit as error:
        if str(error) != "FAIL: RSRC1 for baseline":
            raise
    else:
        raise SystemExit("FAIL: modified rounding mode was accepted")
print("PASS: modified FP rounding mode is rejected")
