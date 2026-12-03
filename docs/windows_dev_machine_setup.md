# Windows 开发机(转换端)环境搭建指南

目标:在 Windows 电脑上建立 WSL2 Ubuntu 22.04 x86_64 环境,安装与板端 Runtime 匹配的 RKNN3 Toolkit,用于把 PI0.5 子模块(先视觉单 block)导出 ONNX 并转换为 .rknn。
板端(ARM64)不安装 Toolkit。

## 0. 前提

- Windows 10 21H2+ 或 Windows 11,管理员 PowerShell。
- 厂商资料已在 `D:\本子\qiyuan\downloads\rk1828`(含 SDK 压缩包与文档)。

## 1. 管理员 PowerShell:安装 WSL2 + Ubuntu 22.04

```powershell
# 一条命令完成 WSL2 + 默认 Ubuntu(如需指定 22.04 用下面两行)
wsl --install
# 或明确指定:
wsl --install -d Ubuntu-22.04

# 安装后重启电脑,然后验证:
wsl -l -v
# 期望看到: Ubuntu-22.04   Running   2   (VERSION 必须是 2)

# 若 VERSION 是 1,升级:
wsl --set-version Ubuntu-22.04 2
wsl --set-default-version 2
```

首次启动 Ubuntu 会要求创建 Linux 用户名/密码(与 Windows 无关,记住即可)。

## 2. WSL Ubuntu 内:核验架构与基础环境

```bash
# 必须是 x86_64(Toolkit 不支持 ARM):
uname -m          # 期望: x86_64
cat /etc/os-release | head -2   # 期望: Ubuntu 22.04

sudo apt update
sudo apt install -y python3-pip python3-venv git build-essential
```

## 3. 定位厂商 Toolkit wheel(从压缩包确认,不猜测包名)

```bash
# WSL 里直接访问 Windows D 盘:
ls /mnt/d/本子/qiyuan/downloads/rk1828/
# 找到 SDK 压缩包(名字类似 RKNN3_SDK_V1.x.x.tar.gz / .zip),列出内容:
#   tar tzf <包名> | grep -iE 'whl|toolkit'     # tar 包
#   unzip -l <包名> | grep -iE 'whl|toolkit'     # zip 包
# 记录: wheel 完整文件名、要求的 Python 版本(3.10 或 3.12)、requirements 文件路径
```

**只有确认 wheel 文件名后才能继续。** 期望形态(以实际为准):`rknn3_toolkit-X.Y.Z-cp310-cp310-manylinux_2_17_x86_64.whl` 之类;cp310→Python3.10,cp312→Python3.12。

## 4. 按 wheel 要求建 Python 环境

```bash
# Ubuntu 22.04 默认 python3 = 3.10;若 wheel 是 cp312:
#   sudo apt install -y python3.12 python3.12-venv  (22.04 仓库有 3.12)
# 以下以 PY=python3.10 或 python3.12 按 wheel 实际选择:
PY=python3
mkdir -p ~/rknn3 && cd ~/rknn3
$PY -m venv .venv && source .venv/bin/activate
pip install -U pip

# 从厂商压缩包解压并安装(路径以第 3 步实际为准):
#   mkdir sdk && tar xzf /mnt/d/本子/qiyuan/downloads/rk1828/<SDK包> -C sdk
#   pip install sdk/**/rknn3_toolkit*.whl
#   pip install -r sdk/**/requirements*.txt   # 如 SDK 附带
```

## 5. PyTorch / ONNX(版本服从 Toolkit requirements)

```bash
# 若 SDK requirements 未限定,用 CPU 版即可(只做导出/转换,不用 GPU):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install onnx onnxruntime safetensors numpy
```

## 6. 验证 Toolkit 导入 + 最小转换

```bash
python -c "import rknn3_toolkit" 2>&1 || python -c "from rknn3 import api" 2>&1
# ↑ 模块名以 SDK 文档/wheel 实际为准;两条都失败则记录报错,检查 wheel 与 Python 版本是否匹配
```

最小转换验证(用 SDK 自带 example 的 ONNX,或一个手写单算子 ONNX):
```bash
# 优先用 SDK 自带示例:
find ~/rknn3/sdk -iname '*.onnx' | head -5
# 用厂商文档(02_开发指南/05_C_API参考)中的最小转换脚本跑一遍,产出 .rknn 文件即算通过。
```

## 7. 通过标准

- [ ] `wsl -l -v` 显示 Ubuntu-22.04 VERSION 2
- [ ] WSL 内 `uname -m` = x86_64
- [ ] toolkit 导入无报错
- [ ] 一个最小 ONNX 成功转成 .rknn(保留命令与输出)

任何一步失败:记录**完整报错原文**发回,不要跳过继续。

## 8. 与板端的文件往来

- Windows ↔ 板端: **U 盘**(推荐, 板端脚本 `import_usb_docs.sh` 自动检测拷贝)或 scp/sftp。
- 厂商资料板端落地: `/userdata/pi05-deploy/vendor-docs/`(linaro 可写, 无需 sudo)。
- 转换产物 `.rknn` + 参考输入输出 `.npz` 也从 U 盘回传板端, 放 `/userdata/pi05-deploy/results/block_ref/`。
