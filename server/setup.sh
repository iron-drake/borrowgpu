#!/usr/bin/env bash
# Sets up the public relay of JaxTab on the server of irondrake.dev. Run it there as root:   bash setup.sh
#
# 1. Installs the relay in /opt/jaxtab, as a service with no rights and little memory.
# 2. Lets the web server Caddy pass https://irondrake.dev/jaxtab/ on to it. Nothing else about the site changes.
#
# Run it again for a newer version, and after running setup.sh of the web site, which writes the settings of Caddy anew. To remove everything:   bash setup.sh remove
set -euo pipefail

VERSION=0.1.0
WHEEL=${WHEEL:-https://github.com/iron-drake/jaxtab/releases/download/v$VERSION/jaxtab-$VERSION-py3-none-any.whl}
PAGE=https://iron-drake.github.io
CADDYFILE=/etc/caddy/Caddyfile

stop() { echo "$1" >&2; exit 1; }
[ "$(id -u)" = 0 ] || stop "Run this as root."
[ -f $CADDYFILE ] || stop "There is no $CADDYFILE. This script is for the server of irondrake.dev."
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

without_relay() { sed '/# JaxTab relay: begin/,/# JaxTab relay: end/d' $CADDYFILE; }
use_caddyfile() {
  caddy validate --adapter caddyfile --config "$1" > "$TMP/log" 2>&1 || { cat "$TMP/log" >&2; stop "Caddy does not accept the change, so its settings stay as they were."; }
  cp -p $CADDYFILE $CADDYFILE.before-jaxtab
  cat "$1" > $CADDYFILE
  systemctl reload caddy
}

if [ "${1:-}" = remove ]; then
  without_relay > "$TMP/Caddyfile"
  use_caddyfile "$TMP/Caddyfile"
  systemctl disable --now jaxtab-relay 2> /dev/null || true
  rm -rf /opt/jaxtab /etc/systemd/system/jaxtab-relay.service
  systemctl daemon-reload
  echo "The relay is gone."
  exit
fi

echo "==> Installing the relay"
if ! python3 -c 'import ensurepip' 2> /dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get -qy -o DPkg::Lock::Timeout=600 update > /dev/null
  apt-get -qy -o DPkg::Lock::Timeout=600 install python3-venv > /dev/null
fi
rm -rf /opt/jaxtab.new
python3 -m venv /opt/jaxtab.new
/opt/jaxtab.new/bin/pip install -q --no-cache-dir 'websockets>=15,<18'
/opt/jaxtab.new/bin/pip install -q --no-cache-dir --no-deps "$WHEEL" # the relay needs no JAX
rm -rf /opt/jaxtab
mv /opt/jaxtab.new /opt/jaxtab

cat > /etc/systemd/system/jaxtab-relay.service <<SERVICE
[Unit]
Description=Relay of JaxTab, introduces browser tabs to Python
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/opt/jaxtab/bin/python -m jaxtab relay --port 4320 --page $PAGE --most-megabytes 50 --most-tabs 200
Environment=XDG_CACHE_HOME=/run/jaxtab
RuntimeDirectory=jaxtab
Restart=always
RestartSec=3
DynamicUser=yes
MemoryMax=200M
CPUQuota=50%
TasksMax=50
LimitNOFILE=2000
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
CapabilityBoundingSet=
SystemCallFilter=@system-service

[Install]
WantedBy=multi-user.target
SERVICE
systemctl daemon-reload
systemctl enable --quiet jaxtab-relay
systemctl restart jaxtab-relay
for _ in $(seq 20); do curl -fs -o /dev/null http://127.0.0.1:4320/ && break; sleep 0.5; done
curl -fs -o /dev/null http://127.0.0.1:4320/ || { journalctl -u jaxtab-relay -n 20 --no-pager >&2; stop "The relay does not answer. The web server was not changed."; }

echo "==> Telling Caddy about it"
without_relay | awk '
  { print }
  /^irondrake\.dev \{$/ && !done {
    print "\t# JaxTab relay: begin (written by server/setup.sh in the repository of jaxtab)"
    print "\tredir /jaxtab /jaxtab/ permanent"
    print "\thandle_path /jaxtab/* {"
    print "\t\treverse_proxy 127.0.0.1:4320"
    print "\t}"
    print "\t# JaxTab relay: end"
    done = 1
  }' > "$TMP/Caddyfile"
grep -q 'JaxTab relay: begin' "$TMP/Caddyfile" || stop "$CADDYFILE looks different than expected, so it was not changed."
use_caddyfile "$TMP/Caddyfile"
echo "Done: https://irondrake.dev/jaxtab/"
