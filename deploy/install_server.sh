#!/usr/bin/env bash
# Installs the voice agent on a Linux server (CyburDial / ViciDial box on Oracle Cloud).
# Run as root from the uploaded project folder:  bash deploy/install_server.sh
set -euo pipefail

APP_DIR=/opt/voice_agent
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "== system packages"
if command -v dnf >/dev/null; then
    dnf install -y python3.11 python3.11-pip python3.11-devel gcc gcc-c++ libsndfile ffmpeg-free 2>/dev/null \
        || dnf install -y python3 python3-pip python3-devel gcc gcc-c++ libsndfile
    PY=$(command -v python3.11 || command -v python3)
elif command -v zypper >/dev/null; then              # ViciBox / openSUSE
    zypper --non-interactive install python311 python311-pip python311-devel gcc gcc-c++ libsndfile1 ffmpeg \
        || zypper --non-interactive install python3 python3-pip python3-devel gcc gcc-c++ libsndfile1
    PY=$(command -v python3.11 || command -v python3)
else                                                 # Ubuntu / Debian
    apt-get update
    apt-get install -y python3 python3-venv python3-pip python3-dev build-essential libsndfile1 ffmpeg
    PY=$(command -v python3)
fi
echo "   python: $($PY --version)"

echo "== project files -> $APP_DIR"
mkdir -p "$APP_DIR"
if [ "$SRC_DIR" != "$APP_DIR" ]; then
    cp -r "$SRC_DIR"/. "$APP_DIR"/
fi
cd "$APP_DIR"
mkdir -p logs data cache recordings

echo "== server settings: more accurate speech-to-text, one thread per vCPU (the home PC used tiny.en / 2)"
sed -i -E 's/^(  model: )tiny\.en/\1base.en/; s/^(  cpu_threads: )[0-9]+/\14/' config.yaml
grep -E '^  (model: base|cpu_threads)' config.yaml

echo "== firewall: SSH for everyone, the agent's ports only for the dialer"
DIALER_IP=${DIALER_IP:-167.235.140.59}               # wolfvisionbpo.i5.tel
if command -v ufw >/dev/null; then
    ufw allow OpenSSH
    for p in 7788 8000; do ufw allow from "$DIALER_IP" to any port "$p" proto tcp; done
    ufw --force enable
    ufw status
fi

echo "== python packages"
"$PY" -m venv .venv
.venv/bin/pip install --upgrade pip wheel
.venv/bin/pip install -r deploy/requirements-server.txt

echo "== speech-to-text model (download once)"
.venv/bin/python -c "
import yaml; from faster_whisper import WhisperModel
m = yaml.safe_load(open('config.yaml'))['asr']['model']
WhisperModel(m, device='cpu', compute_type='int8'); print('   model ready:', m)"

echo "== agent voice: piper runs here (~0.4 s a sentence) instead of edge over the internet (~1 s)"
mkdir -p models/piper
(cd models/piper && ../../.venv/bin/python -m piper.download_voices en_US-amy-medium)
sed -i -E 's/^(  engine: )[a-z0-9]+/\1piper/; s/^(  voice: )[A-Za-z0-9_-]+/\1en_US-amy-medium/' config.yaml

echo "== service (starts on boot, restarts if it crashes)"
cp deploy/voice-agent.service /etc/systemd/system/voice-agent.service
systemctl daemon-reload
systemctl enable --now voice-agent
sleep 3
systemctl --no-pager status voice-agent | head -n 12
echo
echo "Done. Logs:  journalctl -u voice-agent -f      Dashboard (via SSH tunnel): http://localhost:8000"
