#!/usr/bin/env bash
# Re-record the README demo (docs/images/demo.gif and docs/videos/demo.mp4).
# Requires: the project installed (make install), Node.js with Playwright, ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/.."

work="$(mktemp -d)"
port=8599
trap 'kill "${server_pid:-}" 2>/dev/null || true; rm -rf "$work"' EXIT

# 1. A real run without an API key; keep the printed output for the terminal segment.
python -m reconloop --seed 42 --no-agent --log-level WARNING --output-dir "$work/output" > "$work/cli.txt"

# 2. Serve the dashboard on that output and record the walkthrough.
RECONLOOP_OUTPUT_DIR="$work/output" python -m streamlit run src/reconloop/dashboard/app.py \
  --server.headless true --server.port "$port" > "$work/streamlit.log" 2>&1 &
server_pid=$!
for _ in $(seq 30); do curl -sf "http://localhost:$port" > /dev/null && break; sleep 1; done
mkdir -p "$work/frames"
node scripts/record_demo.js "$work/cli.txt" "$work/frames" "http://localhost:$port"

# 3. Encode: MP4 at full size, GIF at 960 px with a palette built from the video.
mkdir -p docs/images docs/videos
ffmpeg -loglevel error -y -framerate 15 -i "$work/frames/f_%05d.png" \
  -c:v libx264 -pix_fmt yuv420p -crf 23 -preset slow -movflags +faststart docs/videos/demo.mp4
ffmpeg -loglevel error -y -framerate 15 -i "$work/frames/f_%05d.png" \
  -vf "fps=10,scale=960:-1:flags=lanczos,palettegen=max_colors=128:stats_mode=diff" "$work/palette.png"
ffmpeg -loglevel error -y -framerate 15 -i "$work/frames/f_%05d.png" -i "$work/palette.png" \
  -lavfi "fps=10,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 docs/images/demo.gif
echo "Wrote docs/images/demo.gif and docs/videos/demo.mp4"
