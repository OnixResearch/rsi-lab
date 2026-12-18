#!/bin/sh
set -eu

mkdir -p /logs/verifier
if python3 /tests/verify_report.py /workspace/report.json; then
    reward=1
else
    reward=0
fi
printf '%s\n' "$reward" > /logs/verifier/reward.txt
