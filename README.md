# RWKV-7 → OpenVINO

本仓库尝试把 RWKV-7 模型导出为 OpenVINO IR，并在 CPU 上运行。当前包含两类输入路径：

- PyTorch 权重（`.pth`）：加载 RWKV-7 单步模型，导出 FP32 或 FP16 IR。
- GGUF 权重（`.gguf`）：读取 GGUF 张量并自行构建计算图；大模型可按层导出，避免一次转换时占用过多内存。

这是实验性项目。不同模型、精度和机器上的转换耗时、内存需求及生成结果会不同；模型权重和导出的 IR 不放在 Git 仓库中。

## 环境准备

建议使用 Python 3.11 和独立虚拟环境。依赖版本见 `requirements.txt`，其中包括 OpenVINO、PyTorch、NNCF 和 NumPy；处理 GGUF 还需要安装 `gguf`（`python -m pip install gguf`）。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 可改用：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Windows 下运行下载脚本需要 Git Bash 或 WSL；也可以自行下载权重，再把文件路径传给转换脚本。

## PyTorch 权重：快速试跑

下载 0.1B 示例权重并导出 FP32、FP16 IR：

```bash
bash scripts/fetch_rwkv7.sh 0.1b
python scripts/export_ov.py models/rwkv7-g1d-0.1b-20260129-ctx8192.pth --mode both
```

权重默认放在仓库的 `models/` 目录。下载脚本支持的模型尺寸以脚本帮助和说明为准；也可以将自己的 `.pth` 文件路径传给 `export_ov.py` 或 `export_big.py`。

## GGUF 权重：分块导出

```bash
python scripts/export_chunked.py path/to/model.gguf --outdir models/ov_chunk --no-gen
```

移除 `--no-gen` 可在导出后尝试 CPU 生成。分批导出部分层时，可使用 `--start` 和 `--end`；相关 IR 与权重文件会写入 `--outdir` 指定的目录。

映射说明：GGUF 中的 `time_mix_key/value/receptance/output` 方阵需要转置，才能匹配模型前向计算使用的权重方向。首层 `v1/v2` 是占位张量，不参与首层计算；后续层的对应张量已与 PTH 核对。正常转换不需要从 PTH 覆盖 `v1/v2`。

OpenVINO 不会直接把这里的 RWKV-7 GGUF 当作可运行模型读取；本仓库的脚本负责解析权重、构图并导出 IR。

## 验证与已知限制

- 仓库作者记录的 0.1B CPU 测试覆盖了 PyTorch 基线、OpenVINO 导出和生成。
- Issue #2 的独立对照测试报告：修正分块路径的方阵转置后，0.1B 输出恢复正常；1.5B Q4_K_M 完整提示词的下一 token 从错误的 `ch` 变为 ` Paris`。测试使用 CPU 版 PyTorch 和 OpenVINO。
- 单图导出大模型可能因内存不足失败；分块导出降低了逐层转换时的峰值内存，但模型加载、编译和生成仍会占用大量内存和时间。
- 结果取决于权重来源、量化方式、软件版本和运行设备。上述记录是特定配置下的测试结果，不代表所有模型文件和机器都已验证。

## 常用脚本

| 脚本 | 用途 |
|---|---|
| `scripts/export_ov.py` | 将 `.pth` 导出为 FP32 / FP16 IR |
| `scripts/export_big.py` | 大型 `.pth` 权重的导出与 CPU 对照 |
| `scripts/gguf_to_ov.py` | 将 GGUF 权重映射到 RWKV-7 单步模型并导出 |
| `scripts/export_chunked.py` | 按层导出 `.pth` 或 `.gguf` 模型 |
| `scripts/quantize_ov.py`、`scripts/int4_demo.py` | 演示 NNCF 权重量化 |
| `scripts/run_torch_baseline.py` | 与 RWKV PyTorch 实现进行生成对照 |

更多参数可运行脚本的 `--help` 查看。
