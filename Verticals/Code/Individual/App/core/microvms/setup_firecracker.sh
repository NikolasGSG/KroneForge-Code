#!/bin/bash
# setup_firecracker.sh
# Bootstraps AWS Firecracker hypervisor in WSL2/Linux

set -e

FC_VERSION="v1.7.0"
ARCH="$(uname -m)"
DOWNLOAD_URL="https://github.com/firecracker-microvm/firecracker/releases/download/${FC_VERSION}/firecracker-${FC_VERSION}-${ARCH}.tgz"
INSTALL_DIR="/usr/local/bin"

echo "[soh_aegis] Bootstrapping AWS Firecracker execution sandbox..."

# Check virtualization
if [ ! -w /dev/kvm ]; then
    echo "ERROR: KVM (/dev/kvm) is not accessible. If you are on WSL2, ensure nested virtualization is enabled."
    exit 1
fi

echo "[soh_aegis] Downloading Firecracker ${FC_VERSION}..."
curl -sL $DOWNLOAD_URL | tar -xz

# Rename and move binaries
mv release-${FC_VERSION}-${ARCH}/firecracker-${FC_VERSION}-${ARCH} $INSTALL_DIR/firecracker
mv release-${FC_VERSION}-${ARCH}/jailer-${FC_VERSION}-${ARCH} $INSTALL_DIR/jailer
rm -rf release-${FC_VERSION}-${ARCH}

# Set permissions
chmod +x $INSTALL_DIR/firecracker
chmod +x $INSTALL_DIR/jailer

# Ensure network TAP devices can be created
# (In a production environment, you might need to set up iptables here to give the microVM internet access)
echo "[soh_aegis] Setting up TAP device creation script..."
cat << 'EOF' > /usr/local/bin/setup_fc_network.sh
#!/bin/bash
TAP_DEV="fc-tap0"
ip tuntap add dev $TAP_DEV mode tap
ip addr add 172.16.0.1/24 dev $TAP_DEV
ip link set dev $TAP_DEV up
EOF
chmod +x /usr/local/bin/setup_fc_network.sh

echo "[soh_aegis] Firecracker installation complete."
firecracker --version


