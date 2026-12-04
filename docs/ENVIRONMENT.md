# 运行环境与校验

## CPU 检索

首页的 CPU 安装命令使用实测版本。FFmpeg 和 ffprobe 需要在 PATH 中。检索单线程运行 BGE 的 ONNX 模型及 CLAP 文本塔，双路余弦排序后融合。首次安装公开模型需要访问 Hugging Face 与 GitHub。下载脚本固定完整提交号，并核对实际使用的模型文件摘要。完成后，检索和阶段一加载本地模型文件。

```bash
python bank/index.py --check-masters --check-vectors
python bank/检索.py --verify-anchors
python scripts/check_frozen_timing.py
```

前者检查 12,939 条母带及增量卷的双路向量。后者实际编码七条英文查询，检查前八每一位的素材 ID 和母带 SHA。项目主包本身另用首页的清单命令校验，两种检查的对象不同。

## Linux GPU 视频模型

原实验用 Python 3.12.3、CUDA 12.8 版 PyTorch 2.8.0、torchvision 0.23.0、FFmpeg 6.1.1 和单张 24 GB RTX 4090。单独建环境以保留已验证的检索依赖。编译扩展需要与 PyTorch 相容的 CUDA 工具链、C++ 编译器和 Python 开发头文件。

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip wheel setuptools packaging ninja
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/stage1-cuda.txt
python -m pip install --no-build-isolation causal-conv1d==1.7.0 flash-attn==2.8.3.post2
bash scripts/download_models.sh --only stage1
python -c 'import torch, flash_attn, causal_conv1d; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False); print(torch.cuda.get_device_name())'
python stage1/train_scale.py inspect
python scripts/check_video_inputs.py
```

MMAudio 提供 Synchformer 的实现和权重。下载器将锁定的 Git 工作树放在 `models/mmaudio`，权重放在 `models/synchformer/ext_weights/`。冻结基础小权重来自主交接包的 `01_frozen_weights/`。所有公开模型锁见 [models.json](../config/models.json)。

## 跑自己的模型与断点

先按首页运行单条视频，或在监测集建立 Step 0。裸视频只接收一个连续的无声视频轨，保留相邻原帧与真实 PTS。原片带音轨时可在自己的工作目录生成静音副本：

```bash
ffmpeg -i input.mp4 -map 0:v:0 -an -c:v copy clip.mp4
python stage1/train_scale.py eval --step 0 --run runs/local
```

如果决定开始自己的实验，最小训练段可用下列命令。它们会在指定的运行目录生成权重和状态。每次停在下一个登记点，先做本轮的独立语义审查，再决定是否继续。

```bash
python stage1/train_scale.py train --step 2 --run runs/local
python stage1/train_scale.py eval --step 2 --run runs/local
python stage1/train_scale.py resume --step 8 --run runs/local
python stage1/train_scale.py eval --step 8 --run runs/local
```

排程含两遍各 211 个逻辑步和各自的确定顺序。检查点保留实际权重、优化器和随机状态。千级原试验最终停于 16 步。

从第 8 步继续前，盲判人员须分别给零步和当前输出计数。监测的是静态留白、严格变化、动静配对、动片误判留白、完整关系、可见细节和清楚窗误弃权。开发实拍和历史 UI 混排时应隐藏端点；等审完再解盲。结果文件为 `runs/local/monitor/step-00000008.json`。字段 `candidate`、`step`、`prediction_sha256`、`baseline_sha256` 对应本次运行和两份原生预测。两份计数放在 `baseline_marks` 和 `marks` 中，键名与 [Monitor](../stage1/训练监测.py) 一致，`semantics` 保存同文件内 `semantic_gate` 的返回值。继续时程序会从原始计数重新计算停线，遇到 warning 需记录复核。历史的盲分只对应原来的权重与原话。

阶段二可选 Captioner 使用独立环境，历史实现用 Transformers 源码提交 `852d7a5b531115f1ffe1fee71ddb728cf3acadff`、bitsandbytes INT8 和 qwen-omni-utils。需要测试该支线时才运行 `bash scripts/download_models.sh --captioner`。
