#!/usr/bin/env bash
# 一键启动整个网站：首页 (Vite dev) + 昇迁智证工作台 (python server.py)
# 用法：./dev.sh            首页默认 http://localhost:5173/
#      SITE_PORT=5200 ./dev.sh   指定首页端口
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKBENCH_DIR="$SCRIPT_DIR/../migration_workbench"
SITE_PORT="${SITE_PORT:-5173}"

BUN=/usr/local/bin/bun
[ -x "$BUN" ] || BUN="$(command -v bun || true)"
[ -n "$BUN" ] || { echo "找不到 bun，请先安装"; exit 1; }

PYTHON3="$(command -v python3 || true)"
[ -n "$PYTHON3" ] || { echo "找不到 python3，请先安装"; exit 1; }

# Ctrl+C / kill 时同时终止两个子服务
pids=()
cleanup() {
  trap - INT TERM
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null; done
  wait 2>/dev/null
}
trap cleanup INT TERM EXIT

"$PYTHON3" "$WORKBENCH_DIR/server.py" --port 8765 &
pids+=($!)

"$BUN" run --cwd "$SCRIPT_DIR" dev --port "$SITE_PORT" --strictPort &
pids+=($!)

echo ""
echo "  昇迁智证整站已启动："
echo "    首页     http://localhost:$SITE_PORT/"
echo "    工作台   http://localhost:8765/"
echo "  按 Ctrl+C 一并关闭"
echo ""

wait