#!/usr/bin/env bash
# Install (or remove) a launchd job that keeps the gateway on the newest GitHub release.
# Each run: newest release only, never backwards, waits for idle, health-checks the new
# version and rolls back if it doesn't come up. See codex_gateway/autoupdate.py.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GATEWAY_LABEL="com.codex-api.gateway"
PORT="8000"
INTERVAL="3600"
UNINSTALL=0

usage() {
	cat <<'EOF'
Usage: scripts/install_autoupdate.sh [options]

Options:
  --label <label>      launchd label of the gateway service (default: com.codex-api.gateway)
  --port <port>        Gateway port, for /healthz (default: 8000)
  --interval <secs>    How often to check for a release (default: 3600)
  --uninstall          Unload and remove the auto-update job
  -h, --help           Show help

The job is installed as <label>.autoupdate and logs to
~/Library/Logs/<label>.autoupdate.log. Try a run by hand with:
  .venv/bin/python -m codex_gateway.autoupdate --dry-run
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
	--label) GATEWAY_LABEL="$2"; shift 2 ;;
	--port) PORT="$2"; shift 2 ;;
	--interval) INTERVAL="$2"; shift 2 ;;
	--uninstall) UNINSTALL=1; shift ;;
	-h | --help) usage; exit 0 ;;
	*) echo "Unknown option: $1" >&2; usage; exit 1 ;;
	esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
	echo "install_autoupdate.sh is macOS (launchd) only." >&2
	exit 1
fi
if ! [[ "$INTERVAL" =~ ^[0-9]+$ ]] || ((INTERVAL < 300)); then
	echo "--interval must be a number of seconds >= 300" >&2
	exit 1
fi

LABEL="${GATEWAY_LABEL}.autoupdate"
PLIST_PATH="$HOME/Library/LaunchAgents/${LABEL}.plist"
LOG_DIR="$HOME/Library/Logs"
mkdir -p "$LOG_DIR" "$HOME/Library/LaunchAgents"

if [[ "$UNINSTALL" -eq 1 ]]; then
	launchctl bootout "gui/$(id -u)" "$PLIST_PATH" >/dev/null 2>&1 || true
	rm -f "$PLIST_PATH"
	echo "Removed $PLIST_PATH"
	exit 0
fi

PYTHON="$ROOT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
	echo "Missing $PYTHON; run 'uv sync' in $ROOT_DIR first." >&2
	exit 1
fi
SERVICE_PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

cat >"$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key><string>${LABEL}</string>
    <key>WorkingDirectory</key><string>${ROOT_DIR}</string>
    <key>ProgramArguments</key>
    <array>
      <string>${PYTHON}</string>
      <string>-m</string>
      <string>codex_gateway.autoupdate</string>
      <string>--repo-dir</string>
      <string>${ROOT_DIR}</string>
      <string>--label</string>
      <string>${GATEWAY_LABEL}</string>
      <string>--health-url</string>
      <string>http://127.0.0.1:${PORT}/healthz</string>
    </array>
    <key>StartInterval</key><integer>${INTERVAL}</integer>
    <key>RunAtLoad</key><false/>
    <key>StandardOutPath</key><string>${LOG_DIR}/${LABEL}.log</string>
    <key>StandardErrorPath</key><string>${LOG_DIR}/${LABEL}.log</string>
    <key>EnvironmentVariables</key>
    <dict>
      <key>PATH</key><string>${SERVICE_PATH}</string>
    </dict>
  </dict>
</plist>
EOF

launchctl bootout "gui/$(id -u)" "$PLIST_PATH" >/dev/null 2>&1 || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
echo "Installed $PLIST_PATH (checks every ${INTERVAL}s; log: ${LOG_DIR}/${LABEL}.log)"
