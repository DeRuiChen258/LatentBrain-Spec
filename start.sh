#!/usr/bin/env bash
# 一键启动 Unitree G1 小参数世界模型大脑可视化控制台
#
# 用法:
#   ./start.sh                                 # 一键启动服务并弹出独立桌面控制台窗口
#   ./start.sh --no-browser                    # 仅启动本地 HTTP 服务，不自动弹窗
#   ./start.sh --port 8765                     # 指定监听端口（若被占用自动顺延）
#   ./start.sh --checkpoint checkpoints/g1_gru_v3/last.pt
#   ./start.sh --method mppi                   # 切换规划算法 (cem | mppi)
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
source "$ROOT/scripts/env.sh"

PORT=8765
HOST="127.0.0.1"
CHECKPOINT="$ROOT/checkpoints/g1_gru_v3_quantized/model_fp16.pt"
if [[ ! -f "$CHECKPOINT" ]]; then
  CHECKPOINT="$ROOT/checkpoints/g1_gru_v3/last.pt"
fi
METHOD="cem"
OPEN_BROWSER=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --no-browser) OPEN_BROWSER=0; shift ;;
    *) echo "未知参数: $1 (使用 --help 查看用法)" >&2; exit 2 ;;
  esac
done

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "[start.sh] 错误：未找到模型权重 $CHECKPOINT" >&2
  exit 1
fi

# 自动探测可用端口，避免端口冲突
PORT="$("$DECISION_PYTHON" -c "
import socket, sys
host, start = sys.argv[1], int(sys.argv[2])
for p in range(start, start + 30):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host, p)) != 0:
            print(p); break
" "$HOST" "$PORT")"

URL="http://${HOST}:${PORT}"
echo "[start.sh] 正在启动 Unitree G1 (Isaac Lab 3 · 53-DoF Inspire FTP 五指灵巧手) 可视化控制台..."
echo "[start.sh] 权重: $CHECKPOINT | 规划器: $METHOD | 地址: $URL"

SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo ""
    echo "[start.sh] 正在安全关闭控制台服务 (PID=$SERVER_PID)..."
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 0.3
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$DECISION_PYTHON" -u "$ROOT/ui/server.py" \
  --checkpoint "$CHECKPOINT" \
  --host "$HOST" \
  --port "$PORT" \
  --method "$METHOD" &
SERVER_PID=$!

# 等待后端就绪（加载 DINOv2-small + BGE + MuJoCo + GPU 预热约 3~6 秒）
READY=0
for _ in $(seq 1 90); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[start.sh] 服务提前退出，请检查上方日志。" >&2
    exit 1
  fi
  if curl -fsS "${URL}/api/telemetry" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.4
done

if [[ "$READY" -ne 1 ]]; then
  echo "[start.sh] 等待服务就绪超时 ($URL)。" >&2
  exit 1
fi

echo "[start.sh] 控制台已就绪：$URL"

if [[ "$OPEN_BROWSER" -eq 1 ]]; then
  if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    if command -v google-chrome >/dev/null 2>&1; then
      echo "[start.sh] 正在以独立应用窗口打开控制台 (google-chrome --app)..."
      google-chrome --app="$URL" --window-size=1480,920 --new-window >/dev/null 2>&1 &
    elif command -v chromium >/dev/null 2>&1; then
      chromium --app="$URL" --window-size=1480,920 --new-window >/dev/null 2>&1 &
    elif command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$URL" >/dev/null 2>&1 &
    elif command -v firefox >/dev/null 2>&1; then
      firefox "$URL" >/dev/null 2>&1 &
    fi
  else
    echo "[start.sh] 未检测到图形显示变量，请手动在浏览器访问：$URL"
  fi
fi

echo "[start.sh] 按 Ctrl+C 停止控制台服务。"
wait "$SERVER_PID"
