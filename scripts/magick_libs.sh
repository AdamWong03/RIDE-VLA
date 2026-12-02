#!/usr/bin/env bash
# A libMagickWand-only library directory, so `LD_LIBRARY_PATH` never points at a whole conda prefix.
#
# `wand` is imported unconditionally by LIBERO's env_wrapper and needs libMagickWand, which is not a
# pip package. The obvious fix -- put the providing environment's `lib/` on `LD_LIBRARY_PATH` -- also
# puts that environment's `libstdc++`, `libgcc_s` and `libgomp` in front of the ones torch and the
# policy environment were built against. A C++ runtime newer than the build aborts inside a kernel
# with no Python traceback, which is indistinguishable from a real crash.
#
# This script links the dynamic closure of libMagickWand into its own directory and leaves the C++
# runtime out, so those resolve from the system exactly as they do when the variable is unset. The
# ImageMagick coder modules stay where they are: MagickCore finds them through `MAGICK_HOME`, not
# through `LD_LIBRARY_PATH`.
#
#   bash scripts/magick_libs.sh --from /path/to/conda/env/lib --out "$HOME/lib/magick"
#   # then, in .env:
#   MAGICK_HOME=/path/to/conda/env
#   LD_LIBRARY_PATH=$HOME/lib/magick
set -euo pipefail

FROM=""
OUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --from) FROM=${2:?--from needs the lib directory holding libMagickWand}; shift 2 ;;
        --out) OUT=${2:?--out needs the directory to build}; shift 2 ;;
        *) echo "ERROR: unknown argument '$1'" >&2; exit 2 ;;
    esac
done
: "${FROM:?--from is required}"
: "${OUT:?--out is required}"
[ -d "$FROM" ] || { echo "ERROR: $FROM is not a directory" >&2; exit 2; }

wand=$(find "$FROM" -maxdepth 1 -name 'libMagickWand-*.so.*' -type f | sort | head -1)
[ -n "$wand" ] || { echo "ERROR: no libMagickWand-*.so.* in $FROM" >&2; exit 2; }

# The closure as the dynamic loader resolves it today, restricted to the libraries this directory
# provides: everything else already resolves from the system.
mapfile -t closure < <(LD_LIBRARY_PATH=$FROM ldd "$wand" | awk '{print $3}' | grep -F "$FROM" | sort -u)

mkdir -p "$OUT"
find "$OUT" -maxdepth 1 -type l -delete
linked=0
for library in "${closure[@]}"; do
    base=$(basename "$library")
    # the C++ runtime is the whole point of this directory: it stays out
    case "$base" in
        libstdc++.so.* | libgcc_s.so.*) continue ;;
    esac
    ln -sfn "$(realpath "$library")" "$OUT/$base"
    linked=$((linked + 1))
done

echo "linked $linked libraries into $OUT"
echo
echo "  MAGICK_HOME=$(dirname "$FROM")"
echo "  LD_LIBRARY_PATH=$OUT"
echo
echo "verify with:"
echo "  LD_LIBRARY_PATH=$OUT python -c 'import wand.image; print(wand.version.VERSION)'"
echo "  LD_LIBRARY_PATH=$OUT ldd \$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), \"lib\", \"libtorch_cpu.so\"))') | grep stdc++"
