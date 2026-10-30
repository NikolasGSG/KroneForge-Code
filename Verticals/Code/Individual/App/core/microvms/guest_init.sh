#!/bin/sh
# Minimal init script for Firecracker microVM guests

mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev

echo "soh_aegis Agent Sandboxed Environment"
echo "Initializing..."

# Start a simple local loopback for agent networking
ip link set dev lo up

# Run whatever agent script is mounted
if [ -f "/agent/start.py" ]; then
    python3 /agent/start.py
else
    echo "No agent instructions found. Dropping to shell."
    /bin/sh
fi

# Cleanup on exit
poweroff -f


