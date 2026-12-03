#!/bin/bash
# 板端变身"U盘": 通过 USB-C OTG 口给 Windows 提供一个虚拟盘。
# 需要 sudo。 用法: sudo bash usb_gadget_start.sh [镜像大小MB, 默认8192]
# 成功后 Windows 会发现新磁盘, 格式化为 exFAT 后拷贝资料进去, 然后在"安全删除硬件"里弹出。
set -e
SIZE_MB="${1:-8192}"
IMG=/userdata/pi05-deploy/usbdisk.img
G=/sys/kernel/config/usb_gadget/pi05xfer

[ "$(id -u)" = 0 ] || { echo "需要 sudo 运行"; exit 1; }

echo "===== 0. 前置检查 ====="
ls /sys/class/udc/ || { echo "无 USB 设备控制器"; exit 1; }
grep -q "^CONFIG_USB_CONFIGFS_MASS_STORAGE=y" /proc/config.gz 2>/dev/null \
  || zcat /proc/config.gz | grep -q "^CONFIG_USB_CONFIGFS_MASS_STORAGE=y" \
  || { echo "内核不支持 mass storage gadget"; exit 1; }
[ -d /sys/kernel/config/usb_gadget ] || modprobe libcomposite || true
mountpoint -q /sys/kernel/config || mount -t configfs none /sys/kernel/config

echo "===== 1. 创建镜像文件 ${SIZE_MB}MB ====="
df -h /userdata | tail -1
if [ ! -f "$IMG" ]; then
  dd if=/dev/zero of="$IMG" bs=1M count="$SIZE_MB" status=progress
fi

echo "===== 2. 配置 gadget ====="
[ -d "$G" ] && { echo "gadget 已存在, 先清理"; bash "$(dirname "$0")/usb_gadget_stop.sh" || true; }
mkdir -p "$G"
cd "$G"
echo 0x2207 > idVendor      # Rockchip VID
echo 0x0006 > idProduct
mkdir -p strings/0x409
echo "pi05xfer" > strings/0x409/serialnumber
echo "RK3588" > strings/0x409/manufacturer
echo "PI05 transfer disk" > strings/0x409/product
mkdir -p configs/c.1/strings/0x409
echo "mass_storage" > configs/c.1/strings/0x409/configuration
mkdir -p functions/mass_storage.usb0
echo 1 > functions/mass_storage.usb0/stall
echo "$IMG" > functions/mass_storage.usb0/lun.0/file
echo 1 > functions/mass_storage.usb0/lun.0/removable
ln -s functions/mass_storage.usb0 configs/c.1/

echo "===== 3. 绑定 UDC(生效) ====="
ls /sys/class/udc/
echo fc000000.usb > UDC && echo "已绑定 fc000000.usb"
echo
echo ">>> 现在请用 USB 线把板子的 OTG/Type-C 口连到 Windows 电脑"
echo ">>> Windows 会发现新磁盘并提示格式化 -> 选 exFAT -> 拷入 rk1828 文件夹 -> 安全弹出"
echo ">>> 弹出后在板端运行: sudo bash $(dirname "$0")/usb_gadget_import.sh"
