#!/usr/bin/env bash
# P12a: clean-environment scenarios in Docker. Exit 0 only if every scenario passes.
#   test-3.10 / test-3.13 : full test suite, no git, no Ollama, --network none (incl. the network-block test)
#   clean-3.12            : wheel install on a bare image, CLI behaviour without git/Ollama, --network none
# Usage: scripts/run-docker-scenarios.sh [scenario ...]   (default: all)
set -uo pipefail
cd "$(dirname "$0")/.."

command -v docker >/dev/null || { echo "docker is not installed (Docker Desktop with WSL2 on Windows)"; exit 2; }

ALL=(test-3.10 test-3.13 clean-3.12)
SCENARIOS=("${@:-${ALL[@]}}")
declare -A RESULT

run_scenario() {
    local name=$1 kind=${1%%-*} py=${1#*-}
    local image="ken-${kind}:${py}"
    echo "=== $name: building $image"
    if ! docker build -q -f "docker/Dockerfile.${kind}" --build-arg "PY=${py}" -t "$image" . >/dev/null; then
        RESULT[$name]="FAIL (build)"; return
    fi
    echo "=== $name: running (network disabled)"
    if docker run --rm --network none "$image"; then RESULT[$name]="PASS"; else RESULT[$name]="FAIL"; fi
}

for s in "${SCENARIOS[@]}"; do
    case "$s" in
        test-*|clean-*) run_scenario "$s" ;;
        *) echo "unknown scenario: $s (known: ${ALL[*]})"; RESULT[$s]="FAIL (unknown)" ;;
    esac
done

echo; echo "=== summary"
status=0
for s in "${SCENARIOS[@]}"; do
    echo "  $s: ${RESULT[$s]}"
    [[ ${RESULT[$s]} == PASS ]] || status=1
done
exit $status
