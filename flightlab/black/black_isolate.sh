#!/usr/bin/env bash
# 必须由共享队列分配 CPU 后进入。隔离项目目录，仅读本版、独立标定、软件和原图。
set -euo pipefail
root="$(pwd -P)"
src="$root/flightlab/black"
test "$(realpath -e -- "$(dirname -- "$0")")" = "$src"
area="$root/flightlab/work/black11/main"
case "$1" in
    v11_独立原图_[0-9]*_[0-9]*_[0-9]*) ;;
    *) echo '需要提供本次独立原图运行的目录名' >&2; exit 2 ;;
esac
[[ "$1" =~ ^v11_独立原图_[0-9]{8}_[0-9]{6}_[0-9]{6}$ ]]
dest="$area/$1"
shift
test "$(realpath -e -- "$dest")" = "$dest"
test -d "$dest/tmp"
case "$1" in
    black_extract.py|black_run.py) program="$1" ;;
    *) echo '入口无效' >&2; exit 2 ;;
esac
shift
mounts=()
for sub in flightlab/black flightlab/lib MoSE3/.venv input Calibration/independent; do
    test "$(realpath -e -- "$root/$sub")" = "$root/$sub"
    mounts+=(--ro-bind "$root/$sub" "$root/$sub")
done
export TMPDIR="$dest/tmp" HOME="$dest/tmp" XDG_CACHE_HOME="$dest/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$src:$root/flightlab/lib"
unset FLIGHTLAB_NATIVE_DIR PYTHONPYCACHEPREFIX
exec bwrap --die-with-parent --ro-bind / / --tmpfs "$root" --dev /dev --proc /proc \
    "${mounts[@]}" --bind "$dest" "$dest" --chdir "$root" \
    "$root/MoSE3/.venv/bin/python" -Bu "$src/$program" "$@"
