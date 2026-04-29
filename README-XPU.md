# Qwen3-ASR — Intel XPU 推理指南

使用 PyTorch + Intel Extension for PyTorch (IPEX) 在 Intel Arc / Xe GPU 上运行 Qwen3-ASR 语音识别。

---

## 目录

1. [硬件与驱动要求](#1-硬件与驱动要求)
2. [环境配置](#2-环境配置)
3. [模型准备](#3-模型准备)
4. [基本用法](#4-基本用法)
5. [参数说明](#5-参数说明)
6. [常见场景示例](#6-常见场景示例)
7. [验证 XPU 可用性](#7-验证-xpu-可用性)
8. [常见问题](#8-常见问题)

---

## 1. 硬件与驱动要求

| 项目 | 要求 |
|------|------|
| GPU | Intel Arc A 系列 / Xe / Battlemage（支持 XPU 的型号） |
| 操作系统 | Windows 11 / Ubuntu 22.04+ |
| Intel GPU 驱动 | Windows: [Intel Arc 驱动](https://www.intel.com/content/www/us/en/download-center/home.html)（31.0.101.5382 及以上）|
| Python | 3.10 或 3.11（推荐） |

---

## 2. 环境配置

### 2.1 创建虚拟环境

```bash
python -m venv venv-xpu
# Windows
venv-xpu\Scripts\activate
# Linux/macOS
source venv-xpu/bin/activate
```

### 2.2 安装 PyTorch（XPU 版本）

PyTorch 2.5 起已**原生内置 XPU 支持**，直接从官方 XPU 渠道安装即可，无需额外依赖：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
```

安装后 `torch.xpu.is_available()` 即可返回 `True`，无需导入任何额外包。

### 2.3（可选）安装 IPEX 获得额外算子优化

IPEX 在 PyTorch 2.5+ 中是**可选的**，安装后 `ipex.optimize()` 会对模型做图级别的算子融合，推理速度通常有 10–30% 提升。不安装也完全可以正常运行。

```bash
# 版本号必须与已安装的 PyTorch 版本严格对齐
pip install intel-extension-for-pytorch==2.5.0   # 对应 PyTorch 2.5.x
```

> 不装 IPEX 时，运行脚本加上 `--no-ipex` 参数（或直接忽略警告），功能不受影响。

### 2.3 安装项目依赖

```bash
# 音频处理库
pip install librosa soundfile

# Qwen3-ASR 模型依赖
pip install -r Qwen3-ASR/requirements.txt
# 或手动安装
pip install transformers>=4.57.6 accelerate>=1.12.0 numpy
```

### 2.4 完整一键安装（Windows）

```bash
# 必装：PyTorch XPU 原生版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu

# 必装：模型和音频依赖
pip install transformers accelerate librosa soundfile numpy
cd Qwen3-ASR && pip install -e . && cd ..

# 可选：IPEX 算子优化（版本需与 PyTorch 对齐）
# pip install intel-extension-for-pytorch==2.5.0
```

---

## 3. 模型准备

### 3.1 模型列表

| 模型 | 用途 | 大小 | 说明 |
|------|------|------|------|
| `Qwen/Qwen3-ASR-1.7B` | 语音识别（主模型）| ~3.5 GB | 精度更高，推荐首选 |
| `Qwen/Qwen3-ASR-0.6B` | 语音识别（主模型）| ~1.2 GB | 速度更快，显存有限时使用 |
| `Qwen/Qwen3-ForcedAligner-0.6B` | 时间戳对齐 | ~1.2 GB | 仅在 `--timestamps` 时加载 |

**ForcedAligner 说明：**
- 只有加了 `--timestamps` 参数时才需要下载，普通识别无需此模型
- 它是独立的非自回归（NAR）模型，输入「音频 + 转录文字」，输出每个词/字的起止时间
- 单段音频最长支持 **180 秒**，超过时自动分块处理
- 两个模型都运行在 XPU 上

### 3.2 从 HuggingFace 自动下载（在线）

脚本支持直接传入 HuggingFace repo ID，首次运行时自动下载：

```bash
# 只做语音识别（不需要时间戳）
Qwen/Qwen3-ASR-1.7B

# 需要时间戳时，脚本会自动拉取以下两个模型
Qwen/Qwen3-ASR-1.7B
Qwen/Qwen3-ForcedAligner-0.6B   # --forced-aligner 默认值
```

> 网络受限时可配置 `HF_ENDPOINT` 使用镜像站：
> ```bash
> set HF_ENDPOINT=https://hf-mirror.com   # Windows
> export HF_ENDPOINT=https://hf-mirror.com  # Linux
> ```

### 3.3 使用本地模型

将模型文件夹下载到本地（包含 `config.json`、`*.safetensors` 等文件），直接传入路径即可：

```
D:\models\Qwen3-ASR-1.7B
D:\models\Qwen3-ForcedAligner-0.6B
```

---

## 4. 基本用法

```
python test-pytorch-xpu.py <model_path> <wav_file> [选项]
```

### 最简调用

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav
```

### 预期输出

```
Intel XPU device(s) available: 1
  xpu:0  Intel(R) Arc(TM) A770 Graphics

Loading audio: audio.wav
  Duration: 8.34s, samples: 133440

Loading model: Qwen/Qwen3-ASR-1.7B
  dtype=torch.bfloat16, target device=xpu:0
  Moving model to xpu:0...
  Applying IPEX optimize...
  Model ready.

Running inference...

===== Transcription =====
Language : 'Chinese'
Text     : '这是一段测试音频的转录结果。'
```

---

## 5. 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_path` | 必填 | — | HuggingFace repo ID 或本地模型目录 |
| `wav_file` | 必填 | — | 输入音频文件路径（支持 wav/mp3/flac 等格式） |
| `--device` | str | `xpu:0` | XPU 设备，多卡时可指定 `xpu:1` |
| `--dtype` | str | `bfloat16` | 模型精度：`bfloat16` / `float16` / `float32` |
| `--max-tokens` | int | `512` | 最大生成 token 数，长音频建议调大 |
| `--batch-size` | int | `1` | 推理批大小，显存充足时可适当增大 |
| `--language` | str | 自动检测 | 强制指定语言（见支持语言列表） |
| `--timestamps` | flag | 关闭 | 输出句子级别时间戳，同时加载 ForcedAligner 模型 |
| `--forced-aligner` | str | `Qwen/Qwen3-ForcedAligner-0.6B` | ForcedAligner 模型路径，仅 `--timestamps` 时生效 |
| `--chunk-size` | float | `60` | 每个推理块的最大秒数；越小时间戳越精细，推理次数越多 |
| `--start` | float | — | 跳过此时间点之前的音频（秒），输出时间戳自动加回偏移 |
| `--end` | float | — | 只处理到此时间点（秒），与 `--start` 配合使用 |
| `--output` | str | 自动 | JSON 输出路径前缀（不含扩展名）；始终写 `<BASE>.full.json`，`--timestamps` 时额外写 `<BASE>.timestamps.json` |
| `--no-ipex` | flag | 关闭 | 跳过 IPEX 优化（用于排查问题） |

### 支持的语言（`--language` 可选值）

```
Chinese  English  Japanese  Korean  French  German  Spanish
Italian  Portuguese  Russian  Arabic  Thai  Vietnamese
（以及其他 Qwen3-ASR 支持的 30 种语言 + 22 种汉语方言）
```

---

## 6. 常见场景示例

### 中文语音识别（自动检测）

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" speech_zh.wav
```

### 强制指定中文，加快解码

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" speech_zh.wav --language Chinese
```

### 英文语音识别

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" speech_en.wav --language English
```

### 使用轻量模型，节省显存

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-0.6B" audio.wav --device xpu:0
```

### 使用本地模型路径

```bash
python test-pytorch-xpu.py "D:\models\Qwen3-ASR-1.7B" audio.wav
```

### 长音频（调大 max-tokens）

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" long_audio.wav --max-tokens 2048
```

### 跳过 IPEX 优化（调试用）

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-0.6B" audio.wav --no-ipex --dtype float32
```

### 多卡环境指定第二块 XPU

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav --device xpu:1
```

### 输出句子级别时间戳

自动下载 `Qwen/Qwen3-ForcedAligner-0.6B` 并同步到 XPU 推理，结果按句子分组：

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav --timestamps
```

输出示例：
```
Timestamps (4 sentences):
  [  0.000s ->   2.880s]  我大大小小一共卖出过三百九十六单。
  [  4.400s ->   8.320s]  十年前呢，我拿到了我人生中第一个MDRT。
  [  9.440s ->  14.400s]  我给你们解释一下，MDRT就是百万圆桌会议。
  [ 18.560s ->  20.640s]  没过几年呢，我又拿到了TOT。
```

### 时间戳 + 保存 JSON

`--timestamps` 时默认自动保存为 `audio.json`，也可用 `--output` 指定路径：

```bash
# 自动保存为 audio.json
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav --timestamps

# 指定保存路径
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav --timestamps --output result.json
```

JSON 格式：
```json
[
  {
    "language": "Chinese",
    "text": "我大大小小一共卖出过三百九十六单。十年前呢...",
    "segments": [
      { "start": 0.0,  "end": 2.88,  "text": "我大大小小一共卖出过三百九十六单。" },
      { "start": 4.4,  "end": 8.32,  "text": "十年前呢，我拿到了我人生中第一个MDRT。" }
    ]
  }
]
```

### 使用本地 ForcedAligner 模型

```bash
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav \
    --timestamps \
    --forced-aligner "D:\models\Qwen3-ForcedAligner-0.6B"
```

### 跳过片头，只识别指定片段

`--start` / `--end` 单位均为秒，两者均为可选。输出的时间戳会自动加上 `--start` 偏移量，
始终对应原始文件的真实位置。

```bash
# 跳过前 90 秒的片头/音乐，识别剩余部分
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" episode.wav --timestamps --start 90

# 只识别 90s ~ 600s 这段（片头 + 片尾都跳过）
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" episode.wav --timestamps --start 90 --end 600

# 只识别某段，不要时间戳
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" episode.wav --start 90 --end 600
```

输出的 `timestamps.json` 时间对应原始文件位置（从 90s 开始），而非从 0 开始：

```json
[
  { "start": 90.04,  "end": 93.12,  "text": "好，我们今天来聊一个话题。" },
  { "start": 93.12,  "end": 97.80,  "text": "这个话题很多人都关心，" }
]
```

---

## 7. 验证 XPU 可用性

运行脚本前，先用以下代码确认环境正常：

```python
import torch
import intel_extension_for_pytorch as ipex

print("PyTorch version:", torch.__version__)
print("IPEX version   :", ipex.__version__)
print("XPU available  :", torch.xpu.is_available())
print("XPU count      :", torch.xpu.device_count())

if torch.xpu.is_available():
    t = torch.randn(4, 4).to("xpu")
    print("XPU tensor OK  :", t.device)
```

输出示例：
```
PyTorch version: 2.5.0+xpu
IPEX version   : 2.5.0
XPU available  : True
XPU count      : 1
XPU tensor OK  : xpu:0
```

---

## 8. 常见问题

### Q: 报错 `Intel XPU not available`

**可能原因及解决方法：**

1. **未安装 IPEX**
   ```bash
   pip install intel-extension-for-pytorch
   ```

2. **驱动版本过旧**
   - Windows：前往 Intel 驱动下载中心更新 Arc 显卡驱动

3. **未导入 IPEX**（PyTorch 原生 XPU 需显式导入）
   ```python
   import intel_extension_for_pytorch  # 必须在 import torch 之后导入
   import torch
   print(torch.xpu.is_available())  # 应为 True
   ```

---

### Q: 显存不足（Out of Memory）

- 切换到轻量模型：`Qwen/Qwen3-ASR-0.6B`
- 降低精度：`--dtype float16`
- 减少批大小：`--batch-size 1`

---

### Q: 推理速度慢

- 确认 IPEX 已安装且未使用 `--no-ipex`
- 使用 `bfloat16`（Intel Arc 原生支持，比 float32 快 2–4×）：`--dtype bfloat16`
- 检查是否真的在跑 XPU 而非 CPU（脚本启动时会打印设备信息）

---

### Q: 音频格式不支持

librosa 支持大多数常见格式（wav / mp3 / flac / ogg / m4a），但 mp3 需要额外的解码器：

```bash
pip install audioread  # 或安装 ffmpeg 并加入 PATH
```

---

### Q: 模型下载失败或超时

配置国内镜像：
```bash
# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python test-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav

# 或使用 modelscope
pip install modelscope
# 将 model_path 替换为 modelscope 路径：qwen/Qwen3-ASR-1.7B
```

---

## 目录结构参考

```
qwen-asr/
├── Qwen3-ASR/              # Qwen3-ASR 原始代码库
│   ├── qwen_asr/           # Python 包
│   └── examples/           # 官方示例
├── test-pytorch-xpu.py     # 本脚本（Intel XPU 推理）
├── test.py                 # OpenVINO 推理版本
└── README-XPU.md           # 本文档
```
