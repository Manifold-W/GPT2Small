#!/usr/bin/env bash
# Run after sourcing DTK. Keep temporary files on the project disk.
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/.hip_build"
mkdir -p "$TMPDIR"
compile_hip() {
    hipcc -O3 --offload-arch=gfx906 -fPIC -shared -x hip "$1" -o "$TMPDIR/$2"
    mv -f "$TMPDIR/$2" "$2"
}
compile_hip causal_softmax.hip causal_softmax.so
compile_hip dcu_ce.hip libdcu_ce.so
