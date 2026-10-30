#!/bin/bash
# build_rootfs.sh
# Builds a minimal Alpine Linux rootfs for Firecracker, injecting Python and Node.js.

set -e

DIR="$(pwd)/images"
mkdir -p $DIR
ROOTFS_IMG="$DIR/alpine-rootfs.ext4"
MNT_DIR="/tmp/alpine-mnt"

echo "[soh_aegis] Building Alpine Linux rootfs at $ROOTFS_IMG"

# Create a 500MB ext4 image file
dd if=/dev/zero of=$ROOTFS_IMG bs=1M count=500
mkfs.ext4 $ROOTFS_IMG

# Download Alpine Mini Root Filesystem
ALPINE_VER="3.19.1"
ALPINE_TAR="alpine-minirootfs-${ALPINE_VER}-x86_64.tar.gz"
if [ ! -f "$DIR/$ALPINE_TAR" ]; then
    echo "[soh_aegis] Downloading Alpine Linux ${ALPINE_VER}..."
    curl -o $DIR/$ALPINE_TAR -L "http://dl-cdn.alpinelinux.org/alpine/v3.19/releases/x86_64/${ALPINE_TAR}"
fi

# Mount the image
mkdir -p $MNT_DIR
sudo mount $ROOTFS_IMG $MNT_DIR

# Extract Alpine into the mounted image
sudo tar -xzf $DIR/$ALPINE_TAR -C $MNT_DIR

# Copy DNS config so apk works inside chroot
sudo cp /etc/resolv.conf $MNT_DIR/etc/

# Inject setup script to run inside the chroot
cat << 'EOF' > setup_inside.sh
#!/bin/sh
apk update
apk add openrc util-linux python3 nodejs
# Configure openrc to work inside Firecracker (ttyS0 is the serial console)
ln -s agetty /etc/init.d/agetty.ttyS0
echo ttyS0 > /etc/securetty
rc-update add agetty.ttyS0 default
rc-update add root default
rc-update add devfs boot
rc-update add procfs boot
rc-update add sysfs boot
# Set root password to empty for easy serial console login in dev
passwd -d root
EOF

sudo mv setup_inside.sh $MNT_DIR/
sudo chmod +x $MNT_DIR/setup_inside.sh

echo "[soh_aegis] Installing Python and Node.js via chroot..."
sudo chroot $MNT_DIR /setup_inside.sh
sudo rm $MNT_DIR/setup_inside.sh

# Unmount
sudo umount $MNT_DIR
echo "[soh_aegis] Rootfs built successfully."

# Download a pre-compiled Linux kernel for Firecracker (vmlinux)
KERNEL_IMG="$DIR/vmlinux.bin"
if [ ! -f "$KERNEL_IMG" ]; then
    echo "[soh_aegis] Downloading pre-compiled Firecracker kernel..."
    curl -o $KERNEL_IMG -L "https://s3.amazonaws.com/spec.ccfc.min/img/quickstart_guide/x86_64/kernels/vmlinux.bin"
fi

echo "[soh_aegis] Execution Environment fully provisioned."


