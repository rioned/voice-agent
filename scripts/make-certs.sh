#!/usr/bin/env bash
# Create the TLS material this app needs to be reachable from other devices.
#
# Why certificates at all: browsers only grant microphone access in a "secure
# context". http://127.0.0.1 counts as one; http://192.168.x.x does not. So a
# phone on the LAN can only use this app over HTTPS.
#
# What this writes (all inside this project, nothing outside it):
#   certs/rootCA.key   private key of a local certificate authority
#   certs/rootCA.crt   the CA itself — install this on each device, once
#   certs/lan-ca.crt   a copy served at /api/ca.crt for downloading
#   certs/server.key   the server's private key
#   certs/server.crt   the server's certificate, valid for every LAN address
#
# Re-run it after your machine's IP changes; it reuses the existing CA, so the
# devices you already set up stay trusting.
#
#   scripts/make-certs.sh                    # own CA (default)
#   scripts/make-certs.sh --ca <dir>         # reuse another CA (rootCA.key/crt)
#                                            # e.g. one your devices already trust
set -euo pipefail
cd "$(dirname "$0")/.."

CERTS="certs"
BORROWED=""
while [ $# -gt 0 ]; do
  case "$1" in
    --ca) BORROWED="${2:?--ca needs a directory}"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$CERTS"
chmod 700 "$CERTS"

# Every address this machine answers on, so one certificate covers them all.
names=(DNS:localhost "DNS:$(hostname)" "DNS:$(hostname).local" IP:127.0.0.1 IP:::1)
while read -r address; do
  [ -n "$address" ] && names+=("IP:$address")
done < <(ip -4 -o addr show scope global 2>/dev/null | awk '{split($4,a,"/"); print a[1]}')
SAN=$(IFS=,; echo "${names[*]}")

if [ -n "$BORROWED" ]; then
  # Reuse a CA the devices on this network already trust, so nobody has to
  # install a second one. Only this project is written to.
  [ -r "$BORROWED/rootCA.key" ] && [ -r "$BORROWED/rootCA.crt" ] \
    || { echo "No readable rootCA.key/rootCA.crt in $BORROWED" >&2; exit 1; }
  cp "$BORROWED/rootCA.crt" "$CERTS/rootCA.crt"
  cp "$BORROWED/rootCA.key" "$CERTS/rootCA.key"
  echo "using the certificate authority from $BORROWED"
elif [ -f "$CERTS/rootCA.key" ] && [ -f "$CERTS/rootCA.crt" ]; then
  echo "reusing the existing certificate authority in $CERTS/"
else
  echo "creating a certificate authority (valid 10 years)"
  openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 3650 \
    -keyout "$CERTS/rootCA.key" -out "$CERTS/rootCA.crt" \
    -subj "/CN=Umvikana Relay Local CA/O=Umvikana" \
    -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" 2>/dev/null
fi

echo "issuing a server certificate for: $SAN"
openssl req -newkey rsa:2048 -nodes -sha256 \
  -keyout "$CERTS/server.key" -out "$CERTS/server.csr" \
  -subj "/CN=Umvikana Relay/O=Umvikana" 2>/dev/null

# 397 days: anything longer is rejected outright by Apple devices.
openssl x509 -req -in "$CERTS/server.csr" -days 397 -sha256 \
  -CA "$CERTS/rootCA.crt" -CAkey "$CERTS/rootCA.key" -CAcreateserial \
  -out "$CERTS/server.crt" \
  -extfile <(printf '%s\n' \
    "basicConstraints=CA:FALSE" \
    "keyUsage=critical,digitalSignature,keyEncipherment" \
    "extendedKeyUsage=serverAuth" \
    "subjectAltName=$SAN") 2>/dev/null

rm -f "$CERTS/server.csr" "$CERTS/rootCA.srl"
cp "$CERTS/rootCA.crt" "$CERTS/lan-ca.crt"   # the copy served for download
chmod 600 "$CERTS/rootCA.key" "$CERTS/server.key"
chmod 644 "$CERTS/rootCA.crt" "$CERTS/lan-ca.crt" "$CERTS/server.crt"

echo
openssl x509 -in "$CERTS/server.crt" -noout -subject -issuer -dates -ext subjectAltName
echo
echo "Done. Start the relay on the LAN with:  ./run.sh --lan"
