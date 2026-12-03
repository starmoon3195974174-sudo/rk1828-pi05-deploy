#!/bin/bash
# 解除 USB 大容量存储 gadget(不读镜像内容)。需要 sudo。
G=/sys/kernel/config/usb_gadget/pi05xfer
[ "$(id -u)" = 0 ] || { echo "需要 sudo 运行"; exit 1; }
[ -d "$G" ] || { echo "gadget 不存在"; exit 0; }
echo "" > "$G/UDC" 2>/dev/null || true
sync
rm -f "$G/configs/c.1/mass_storage.usb0" 2>/dev/null || rm -rf "$G/configs/c.1/mass_storage.usb0" 2>/dev/null || true
rm -rf "$G/functions/mass_storage.usb0" "$G/configs/c.1/strings" "$G/configs/c.1" "$G/strings" "$G" 2>/dev/null || true
echo "gadget 已移除"
