#!/bin/sh
# Runs inside docker/Dockerfile.clean with --network none: a machine with Python only (no git, no Ollama).
# Spec v3 F.2 scenarios 1 (clean machine: setup guides, no crash) and 4 (no git: plain-folder mode),
# plus "Ollama missing -> clear errors, never a traceback".
set -u
fail=0

check() { # check <name> <expected exit> <must-contain> -- command...
    name=$1 expected=$2 needle=$3
    shift 3
    out=$("$@" 2>&1)
    code=$?
    if [ "$code" -ne "$expected" ]; then
        echo "FAIL $name: exit $code (expected $expected)"; echo "$out" | tail -20; fail=1; return
    fi
    if ! printf '%s' "$out" | grep -qi -- "$needle"; then
        echo "FAIL $name: output lacks '$needle'"; echo "$out" | tail -20; fail=1; return
    fi
    if printf '%s' "$out" | grep -q "Traceback"; then
        echo "FAIL $name: traceback in output"; echo "$out" | tail -20; fail=1; return
    fi
    echo "PASS $name"
}

mkdir -p /work/demo && cd /work/demo || exit 1
printf 'def merge_settings(a, b):\n    return {**a, **b}\n' > config.py
printf '# Demo\n\nSettings are merged.\n' > README.md
printf 'secret.txt\n' > .gitignore

check "version"               0 "ken "                    ken --version
check "help"                  0 "Usage"                   ken --help
check "setup without ollama"  0 "Ollama is not installed" ken setup --yes
check "config written"        0 "config"                  ls "${XDG_CONFIG_HOME:-$HOME/.config}/ken"
check "status without index"  1 "No ken index"            ken status
check "search without index"  1 "No ken index"            ken search "merge settings"
check "add without ollama"    1 "ollama"                  ken add .
check "model list offline"    0 "not reachable"           ken model list

if [ "$fail" -ne 0 ]; then echo "clean scenario: FAILED"; exit 1; fi
echo "clean scenario: PASSED"
