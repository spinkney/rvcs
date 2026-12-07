"""The observer emits the normalized amount and the policy bit as ASCII."""

import subprocess
import sys


seed = int(sys.stdin.buffer.readline(), 16)
amount = -(1 + ((seed >> 1) % 4))
amount = abs(amount)
amount = abs(amount)
bit = str(seed & 1).encode()
flag = subprocess.run(["node", "policy.js"], input=bit, capture_output=True, check=True).stdout
sys.stdout.buffer.write(str(amount).encode() + b"," + flag)
