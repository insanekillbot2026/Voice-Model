#!/usr/bin/env bash
# Puts the site on https://DOMAIN with a free Let's Encrypt certificate.
# Run as root:  bash deploy/setup_https.sh atlas.idristech.com
set -euo pipefail
DOMAIN=${1:?usage: setup_https.sh your.domain.com}
PASSFILE=/etc/nginx/voice-agent.htpasswd

echo "== packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q nginx certbot python3-certbot-nginx apache2-utils

echo "== login file (empty = nobody gets in until you set a password)"
[ -f "$PASSFILE" ] || install -m 640 -o root -g www-data /dev/null "$PASSFILE"

echo "== nginx site"
cat > /etc/nginx/sites-available/voice-agent <<EOF
server {
    listen 80;
    server_name $DOMAIN;

    # logins are handled by the app itself (sign up / log in on the home page)
    location /api/phone/ { deny all; }   # only the dialer, straight to port 8000

    client_max_body_size 20m;          # a caller's turn of audio from the talk page
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host \$host;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 120s;
    }
}
EOF
ln -sf /etc/nginx/sites-available/voice-agent /etc/nginx/sites-enabled/voice-agent
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx

echo "== firewall: web ports open (8000/7788 stay limited to the dialer)"
ufw allow 'Nginx Full'

echo "== HTTPS certificate (renews by itself)"
certbot --nginx -d "$DOMAIN" --non-interactive --agree-tos --register-unsafely-without-email --redirect
systemctl reload nginx
echo
echo "Done: https://$DOMAIN"
echo "Open it and sign up: the first account becomes the owner."
