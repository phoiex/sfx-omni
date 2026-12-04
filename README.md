# 通用音效 Omni · SFX Omni

给一段静音短视频，找出可能出声的动作，写出有画面依据的英文检索句，再从 12,939 条真实音效里取回候选。项目的长期目标还包括盲听选材、剪辑放置和缺声时按需生成。本仓库交付阶段一的原生视频推理、训练与检索代码，另附阶段二盲听路由的研究实现。

当前基准是原生 LFM3、冻结的 25 Hz 快流、五对真实相邻帧和纯语言 LoRA。千级训练实跑止于第 16 步。交接的联合基础权重和盲听读出层是两个用途不同的产物。研究结果和使用边界见 [项目现状](docs/PROJECT_STATUS.md)。

## 在自己的机器上接入

需要 Python 3.12、Git、FFmpeg 和 ffprobe。检索可在 CPU 上跑；视频模型需要原生 CUDA BF16。依赖与 GPU 原生算子安装步骤见 [环境说明](docs/ENVIRONMENT.md)。

```bash
git clone https://github.com/phoiex/sfx-omni.git
cd sfx-omni
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/retrieval.txt
```

向项目所有者取得主交接目录的读取权限。在自己的设备上把主目录的**内容**下载到 `assets/`。已配置 rclone 的用户可运行下面的命令，将 `mydrive` 换成自己的 remote 名称。文件夹若在「与我共享」中，也可直接使用获授权的文件夹 ID 作为 `--drive-root-folder-id`，从 remote 根复制。

```bash
rclone copy 'mydrive:SFX-Omni-Handoff' ./assets --progress
bash scripts/download_models.sh
python scripts/verify_gdrive_assets.py --root assets
```

目录应为 `assets/MANIFEST_SHA256.json`、`assets/01_frozen_weights/`、`assets/02_sfx_bank_12939/` 和 `assets/03_video_datasets/`。校验默认逐字节检查主包 69,749 个文件。独立确认资料如另获授权，请存放在仓库和主包以外，校验器可附加参数 `--confirmation-root /path/to/confirmation`。

## 先跑三个可核对的结果

```bash
python stage1/train_scale.py inspect
python scripts/check_video_inputs.py
python bank/检索.py --verify-anchors
```

第一条核训练排程、目标词元和冻结帧对；应看到每遍 1,444 次曝光、211 步。第二条用真实训练、开发、同钟 UI 视频各解码一个窗。第三条实编码七条固定查询并核对全部 56 个候选的身份和位置。

```bash
python bank/检索.py --text 'A wooden stick taps a hard wooden surface.'
python bank/检索.py --text 'No distinct sound-producing action is visible.' --route-only
```

第一条给出母带相对路径、SHA256 和双路名次。第二条返回留白状态。有声音检索句才进入音效库。只做 CPU 检索时，模型下载命令可加 `--only retrieval`。

## 视频推理和研究入口

在下述 GPU 环境中，取一段只有视频轨、至少十帧且不超过 16 秒的短片，以干净初值运行：

```bash
python stage1/train_scale.py video --step 0 --video clip.mp4 --video-policy automatic --output output/clip
python bank/检索.py --native-jsonl output/clip/原预测.jsonl
```

`--video-policy across` 为整窗对照。自动提议为空会留下空提议记录。开发评测还会另存一条整窗对照答案。已有本仓库生成的检查点时，用同一 `--run` 和对应 `--step` 复载。

| 入口 | 用途 |
|---|---|
| [阶段一训练与推理](stage1/train_scale.py) · [数据契约](stage1/data_contract.py) · [第二遍顺序](stage1/epoch_order.py) | 原生模型、固定采样、断点续训及独立开发评测 |
| [训练监测](stage1/训练监测.py) | 逐步监督量、时序零漂移与语义停线 |
| [检索索引](bank/index.py) · [检索入口](bank/检索.py) | 校验矩阵与母带，按英文原话取回 Top 8 |
| [阶段二四候选盲听](stage2/p12/README.md) · [音效路由蓝图](stage2/p13/README.md) | 选材与拒识的前期探索 |

仓库只含代码、文档和固定版本信息。音效的作者、来源和使用许可可在受限包 `02_sfx_bank_12939/ATTRIBUTION.tsv` 中逐项查阅。
