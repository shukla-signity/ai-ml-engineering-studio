#!/usr/bin/env bash
# Starts a single-node Garage container for spiking.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

docker stop garage-spike 2>/dev/null || true
docker rm   garage-spike 2>/dev/null || true

docker run -d \
  --name garage-spike \
  --cpus 1 \
  --memory 512m \
  --memory-swap 512m \
  --pids-limit 128 \
  -p 127.0.0.1:3900:3900 \
  -p 127.0.0.1:3903:3903 \
  -v "$SCRIPT_DIR/garage.toml":/etc/garage.toml:ro \
  dxflrs/garage:v2.6.0 \
    /garage server

echo "Waiting for Garage to start..."
sleep 5

# Apply single-node layout
docker exec garage-spike /garage layout assign \
  --zone spike --capacity 1G \
  "$(docker exec garage-spike /garage node id 2>&1 | grep -oE '[0-9a-f]{64}')"

docker exec garage-spike /garage layout apply --version 1

echo "Garage is up. Admin API: http://localhost:3903"
