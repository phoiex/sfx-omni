# 四候选盲听路由

这条研究路线在视频查询和四个真实候选声轨之间作选择。模型获得源视频的视觉信息和候选的音频表征，推理输入隐藏素材名及原始标签。允许多个候选适配，也允许拒绝整组。边缘似然损失按可接受候选集合计算。

- `src/frozen.py` 加载封板的 joint-1000 基础权重，检查冻结源码和特征来源。
- `src/audio.py` 编码候选音频，`src/router.py` 定义候选读出层、损失及拒绝分。第 100 步是历史验证选出的读出层，权重位于主交接包 `01_frozen_weights/p12-readout-step100.safetensors`。其中 20 个张量只表示读出层。
- `scripts/run_router.py --help` 列出旧实验的预处理、训练与预测接口，`configs/experiment-v1.json` 保存实际四候选配置。重新运行旧实验还需自行制备四候选监督清单、对应音频和视觉缓存。本次发布的 1,444 条阶段一曝光并非该盲听清单。
- `scripts/compare_routes.py` 与 `score_audio_dependency.py` 对比候选置换、音频变换及拒绝。给普通新视频找音效，请使用仓库首页的阶段一和检索命令。

封板权重可直接做 CPU 只读检查：

```sh
python stage2/p12/scripts/inspect_readout.py assets/01_frozen_weights/p12-readout-step100.safetensors
```
