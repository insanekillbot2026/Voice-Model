#!/usr/bin/env bash
# Moves the agent's AudioSocket (call audio) port from 9092 to 7788 on the Contabo VPS.
# Run as root on 169.58.56.181:  bash set_port_7788.sh
set -euo pipefail
APP_DIR=${APP_DIR:-/opt/voice_agent}
DIALER_IP=${DIALER_IP:-167.235.140.59}   # wolfvisionbpo.i5.tel
cd "$APP_DIR"

echo "== config: AudioSocket port -> 7788"
sed -i 's/9092/7788/g' config.yaml agent/config.py agent/telephony.py
grep -n '7788' config.yaml agent/config.py | head

echo "== firewall: 7788 + 8000 only from the dialer, drop old 9092"
if command -v ufw >/dev/null; then
    ufw allow from "$DIALER_IP" to any port 7788 proto tcp
    ufw allow from "$DIALER_IP" to any port 8000 proto tcp
    ufw --force delete allow from "$DIALER_IP" to any port 9092 proto tcp 2>/dev/null || true
    ufw status | grep -E '7788|8000|9092' || true
fi

echo "== restart agent"
systemctl restart voice-agent
sleep 5
ss -ltnp | grep -E ':7788|:8000' || { echo "!! not listening - check: journalctl -u voice-agent -n 50"; exit 1; }
echo "Done: agent listening on 7788 (audio) and 8000 (http)."
