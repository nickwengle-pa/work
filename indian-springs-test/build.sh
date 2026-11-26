#!/bin/sh
# Indian Springs Estates build sequence (concept test): one command, data -> layers -> picture -> sound -> master.
set -e
LIB=/home/user/lemomo-ai/lemo-opuscar
HERE=$(cd "$(dirname "$0")" && pwd)
export LIB
export PATH="$LIB/.venv/bin:$PATH"          # ffmpeg 7+ (from imageio-ffmpeg) is linked into the library venv here
[ -f "$LIB/core/render/video.mjs" ] || { echo "set LIB to the library folder"; exit 1; }
cd "$HERE"

# project-only Python packages (OpenCV for tracing the plan), never in the library venv
[ -x .venv/bin/python ] || { uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy pillow opencv-python-headless ezdxf shapely pyproj; }

# the master plan sheet at 150 dpi (1 px = 1 ft at 1" = 150')
[ -f plan/hi-1.png ] || pdftoppm -r 150 -png -singlefile plan/master_plan.pdf plan/hi-1

# the master plan DWG -> DXF (LibreDWG's dwg2dxf, built locally from github.com/LibreDWG/libredwg release 0.14)
DWG2DXF=${DWG2DXF:-/home/user/lemomo-ai/tools/libredwg/bin/dwg2dxf}
[ -f plan/master_plan.dxf ] || LD_LIBRARY_PATH="$(dirname "$DWG2DXF")/../lib" "$DWG2DXF" -y -o plan/master_plan.dxf plan/master_plan.dwg

# real-world layers (USGS, public domain), PDF placement and tracing, then the DWG geometry and design grading
"$LIB/.venv/bin/python" tools/fetch_site.py
"$LIB/.venv/bin/python" tools/tiles.py data/context 40.578 -79.180 40.606 -79.132 15 usgs
"$LIB/.venv/bin/python" tools/georef.py
.venv/bin/python tools/layers.py
cp data/buildings.json data/buildings_pdf.json
.venv/bin/python tools/dwg_extract.py
.venv/bin/python tools/grade_dwg.py

# picture, sound, master
cd "$LIB"
node core/render/events.mjs "$HERE" --size 1080x1920
node core/render/video.mjs "$HERE" --size 1080x1920 --fps 24 --workers 4 --out "$HERE/out/video.mp4"
"$LIB/.venv/bin/python" "$HERE/mix.py"
sh core/render/mux.sh "$HERE/out/video.mp4" "$HERE/out/mix.wav" "$HERE/indian-springs-test.mp4" 24 1
