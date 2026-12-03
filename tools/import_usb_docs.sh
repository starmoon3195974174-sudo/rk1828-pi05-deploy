#!/bin/bash
# 从 U 盘导入厂商资料到 /userdata/pi05-deploy/vendor-docs/
# 前提: Windows 上已把 D:\本子\qiyuan\downloads\rk1828 整个文件夹拷到 U 盘根目录或任意位置。
# 用法: 插上 U 盘后执行  bash import_usb_docs.sh
# 幂等; 不删除 U 盘任何文件(只读复制)。
set -e
DEST=/userdata/pi05-deploy/vendor-docs
mkdir -p "$DEST"

echo "===== 1. 已挂载的 U 盘 ====="
ls /media/linaro/ 2>/dev/null || { echo "未发现 /media/linaro 下的挂载点, 请确认 U 盘已插入并被桌面自动挂载"; exit 1; }

echo; echo "===== 2. 在 U 盘上找 rk1828 资料目录 ====="
SRC=""
for m in /media/linaro/*/; do
  echo "-- 检查 $m"
  # 常见位置: 根目录/rk1828, downloads/rk1828, 或直接就是资料内容
  for cand in "$m/rk1828" "$m/downloads/rk1828" "$m"; do
    if [ -d "$cand" ] && ls "$cand" 2>/dev/null | grep -qiE 'RKNN3|开发资料|SDK'; then
      SRC="$cand"; break
    fi
  done
  [ -n "$SRC" ] && break
done
[ -n "$SRC" ] || { echo "未在 U 盘找到包含 RKNN3/开发资料 的目录, 请把 rk1828 文件夹放到 U 盘根目录"; exit 1; }
echo "找到资料目录: $SRC"
du -sh "$SRC"

echo; echo "===== 3. 复制到 $DEST (rsync 可断点续传) ====="
df -h /userdata | tail -1
rsync -a --info=progress2 "$SRC"/ "$DEST"/ 2>/dev/null || cp -rv "$SRC"/. "$DEST"/ | tail -3

echo; echo "===== 4. 校验 ====="
du -sh "$DEST"
find "$DEST" -maxdepth 3 -iname '*.pdf' | head -20
echo '--- 头文件 ---'
find "$DEST" -iname 'rknn3*.h' -o -iname 'rknn_api*.h' 2>/dev/null | head -10
echo '--- toolkit wheel ---'
find "$DEST" -iname '*.whl' 2>/dev/null | head -10
echo "完成。资料位置: $DEST"
