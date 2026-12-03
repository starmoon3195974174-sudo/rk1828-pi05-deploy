#!/bin/bash
# Windows 拷完并弹出后: 解除 gadget, 回环挂载镜像, 把资料复制到 vendor-docs。
# 需要 sudo。 用法: sudo bash usb_gadget_import.sh
set -e
IMG=/userdata/pi05-deploy/usbdisk.img
G=/sys/kernel/config/usb_gadget/pi05xfer
MNT=/mnt/usbimg
DEST=/userdata/pi05-deploy/vendor-docs
[ "$(id -u)" = 0 ] || { echo "需要 sudo 运行"; exit 1; }

echo "===== 1. 解除 gadget 绑定 ====="
if [ -d "$G" ]; then
  echo "" > "$G/UDC" 2>/dev/null || true
fi
sync

echo "===== 2. 回环挂载镜像 ====="
mkdir -p "$MNT"
mount -o loop "$IMG" "$MNT"
ls -la "$MNT"

echo "===== 3. 复制资料 ====="
mkdir -p "$DEST"
if [ -d "$MNT/rk1828" ]; then SRC="$MNT/rk1828"; else SRC="$MNT"; fi
rsync -a --info=progress2 "$SRC"/ "$DEST"/ 2>/dev/null || cp -rv "$SRC"/. "$DEST"/ | tail -5

echo "===== 4. 卸载并清理 gadget ====="
umount "$MNT"
if [ -d "$G" ]; then
  rm -f "$G/configs/c.1/mass_storage.usb0" 2>/dev/null || rm -rf "$G/configs/c.1/mass_storage.usb0"
  rm -rf "$G/functions/mass_storage.usb0" "$G/configs/c.1/strings" "$G/configs/c.1" "$G/strings" "$G"
fi

echo "===== 5. 校验 ====="
du -sh "$DEST"
find "$DEST" -maxdepth 3 -iname '*.pdf' | head -20
find "$DEST" -iname 'rknn3*.h' -o -iname 'rknn_api*.h' 2>/dev/null | head -10
find "$DEST" -iname '*.whl' 2>/dev/null | head -10
chown -R linaro:linaro "$DEST"
echo "完成。资料位置: $DEST (镜像 $IMG 保留, 可重复使用)"
