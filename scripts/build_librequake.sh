#!/usr/bin/env bash
# Builds everything needed to play without the commercial Quake data:
#   - Quakespasm (engine / dedicated server)
#   - LibreQuake (free replacement game data): progs.dat + maps
# Result: $OUT/quakespasm and $OUT/qroot/id1 (usable as --basedir $OUT/qroot)
#
# Needs: git, gcc, make, cmake, g++, libsdl2-dev, libvorbis-dev, libembree-dev, libtbb-dev, zlib
set -euo pipefail
OUT=${OUT:-$PWD/quake}
MAPS=${MAPS:-"dm/lqdm1 dm/lqdm2 dm/lqdm3 dm/lqdm4 dm/lqdm8 dm/lqdm11 e1/lq_e1m1 e1/lq_e1m2 e1/lq_e1m3"}
mkdir -p "$OUT/src" && cd "$OUT/src"

[ -d quakespasm ] || git clone --depth 1 https://github.com/sezero/quakespasm.git
make -C quakespasm/Quake -j"$(nproc)" USE_SDL2=1 USE_CODEC_MP3=0
cp quakespasm/Quake/quakespasm "$OUT/quakespasm"

[ -d fteqw ] || { git clone --depth 1 --filter=blob:none --sparse https://github.com/fte-team/fteqw.git \
                 && git -C fteqw sparse-checkout set engine/qclib engine/common; }
make -C fteqw/engine/qclib qcc

[ -d ericw-tools ] || git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/ericwa/ericw-tools.git
cmake -S ericw-tools -B ericw-tools/build -DDISABLE_TESTS=ON -DDISABLE_DOCS=ON -DENABLE_LIGHTPREVIEW=OFF -DCMAKE_BUILD_TYPE=Release
make -C ericw-tools/build -j"$(nproc)" qbsp vis light
B=$PWD/ericw-tools/build

[ -d LibreQuake ] || git clone --depth 1 https://github.com/lavenderdotpet/LibreQuake.git
(cd LibreQuake/qcsrc && ../../fteqw/engine/qclib/fteqcc.bin)

cd LibreQuake/lq1/maps
for f in src/brushmodels/*.map; do
  n=$(basename "$f" .map); [ -f "$n.bsp" ] || { "$B/qbsp/qbsp" "$f" "$n.bsp" >/dev/null && "$B/light/light" "$n.bsp" >/dev/null; }
done
for m in $MAPS; do
  n=$(basename "$m")
  [ -f "$n.bsp" ] && continue
  echo "kompiliere $n ..."
  "$B/qbsp/qbsp" -bspx "src/$m.map" "$n.bsp" >/dev/null && "$B/vis/vis" -fast "$n.bsp" >/dev/null && "$B/light/light" "$n.bsp" >/dev/null
done
cd "$OUT"
mkdir -p qroot && ln -sfn "$OUT/src/LibreQuake/lq1" qroot/id1
echo "Fertig: --engine $OUT/quakespasm --basedir $OUT/qroot"
