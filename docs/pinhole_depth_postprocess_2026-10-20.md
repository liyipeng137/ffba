# 普通图片最终点过滤与 depth 后处理验证

2026-10-20，基于 main `2e1f1a2` 加本次未提交实现。普通图片已接入最终1°三角化角复检与可关闭的10D裁切；可选 depth 后处理已完整运行真实 TSDF、mesh 回投和 LingBot。depth 后处理默认关闭。

本次验证确认了执行、数据关联和输出契约，并观察到整体稀疏锚点一致性改善；没有深度或位姿真值，也未训练高斯，不能据此判断所有帧或下游质量均有提升。

## 实施范围

- 普通图片在所有 BA 和观测清理结束后调用一次公共最终点过滤，默认1°、10D；前馈和已有 pose 输入均生效。双鱼眼保留物理镜头光心去重和原有执行位置。
- `depth_postprocess.enabled: true` 才运行 depth 后处理。该阶段使用最终相机与稀疏点，初始 low/high K 只用于将原始 depth 对齐到工作 RGB 网格，不改变最终 pose、K 或稀疏点。
- 原有尺度校正、错层检测、TSDF、回投与 LingBot 逻辑统一到 `ffba/depth/`；旧脚本保留为薄 CLI，另提供 `scripts/postprocess_depth.py`。
- 未标记帧采用尺度校正 depth，标记帧采用 LingBot depth；没有坏帧时跳过 TSDF、回投及模型加载。缺失输入、空几何、无回投支持或不完整缓存均明确报错。
- 输出 depth 为最终场景单位的 camera-Z。float32 NPY 是主输出，PNG 使用 depth×1000 编码，范围有限；没有外部尺度时并非绝对米制。

完整用法见 [README](../README.md)，局部配置见 [configs/pinhole_depth.yaml](../configs/pinhole_depth.yaml)。本次未加入实验性的 BA 循环前置过滤，也未更改人物 mask。

## 数据和配置

数据为 `/kiri/img_data/KiriEngine-nerf/image`，共有529张1440×1920图片。本次按文件顺序每8张取一张，共67张，覆盖序列全程；并非529张全量验证。

在默认配置上使用以下覆盖，其余初始化、匹配、三轮 refinement 和检测阈值保持默认。人物及天空 mask 均保持默认关闭；双鱼眼 `pinhole_size` 仍为1024，不参与普通图像工作尺寸计算。

```yaml
pipeline:
  mode: standard
  input_order: ordered
input:
  format: pinhole
  subsample: 8
bae:
  matrix_free_normal: true
depth_postprocess:
  enabled: true
```

运行依赖包括 Open3D 0.19.0、已有 Pi3X / VGGSfM / BAE 环境和真实 LingBot 权重 `robbyant/lingbot-depth-pretrain-vitl-14-v0.5`。修复使用 CUDA、fp16、batch size 1。运行前冻结581个实现／配置文件及67张源图的 SHA256，运行结束复核全部一致。

管道耗时193.40秒，其中初始化49.64秒、refinement 60.69秒、depth 后处理82.91秒；外部验证包装总计195.07秒。另行下载权重和加载预检不计入该耗时。启动 shell 有两次进入 Python 之前的 Conda 初始化错误，记录已保留；实际 Python 管道首次执行即成功，未重调阈值或强行指定坏帧。

## 最终点过滤

原有重建规则保留58/67张注册图片，其余9张在此前重建筛选中被移除。最终过滤前后注册集合不变。

| 阶段 | 点数 | 观测数 | 本阶段删除 |
| --- | ---: | ---: | --- |
| 所有 BA 与观测清理完成 | 16,590 | 61,576 | — |
| 最终1°复检后 | 16,585 | 61,566 | 5点、10观测 |
| 最终10D裁切后 | 16,584 | 61,564 | 1点、2观测 |

`D = 7.76295155` 场景单位，距离上限77.62951551。独立计算最终最小有效锐角为1.045572°，最远点到最近相机为0.672919D。过滤前后相机、位姿、图像观测坐标和保留点的 XYZ、颜色、track 完全一致；最终五个 COLMAP bin 与过滤后快照逐字节相同。这验证了只删点的行为，不能据此宣称位姿改善。

## Depth 后处理

尺度校正的全局锚点尺度为0.9717732，coarse 到 refined 的 Sim3 尺度为1.0057451。58帧中39帧使用逐帧拟合，18帧因锚点不足使用全局回退，1帧因拟合尺度超出 clamp 回退。

错层检测首轮36/58帧具备足够观测支持，自适应阈值为0.07611，自然标记4帧；第二轮无新标记。其余22帧首轮缺乏足够评分支持，不能将“未标记”解释为质量通过。

| 工作图片名 | 原始图片名 | 最终来源 |
| --- | --- | --- |
| frame_000010.png | frame_00081.jpg | LingBot |
| frame_000012.png | frame_00097.jpg | LingBot |
| frame_000023.png | frame_00185.jpg | LingBot |
| frame_000035.png | frame_00281.jpg | LingBot |

TSDF 仅融合未标记的54帧，得到3,188,321顶点／5,831,800三角面 mesh；仅对上述4帧回投并运行真实 LingBot。最终58帧 depth 全部完成：54帧来自尺度校正，4帧来自修复。工作图网格为1400×1904。

独立验收确认所有最终名称、形状、来源逐值一致，448个输出文件 SHA 全部匹配；PNG 无饱和。初始 high K 按图片名对独立 refinement NPZ 比较完全一致；若使用 `image_id - 1` 关联原数组，58帧中的56帧会错配，现实现已避免。初始 low K 未另外导出独立原始 tensor，本次只验证名称、尺寸和精确 low/high 金字塔变换，不能将其称为独立原 tensor 对比。

## 一致性指标及限制

在三组 depth 均有效的61,374个共同稀疏锚点上，以最终 pose 投影点的 camera-Z 为参考，统计 `abs(depth - Z) / Z`。raw 为映射到工作网格的原始前馈 depth，corrected 为初步尺度校正，final 为合并修复结果。

| Depth | 相对Z误差中位数 | P90 |
| --- | ---: | ---: |
| raw | 3.139% | 8.721% |
| corrected | 0.765% | 3.311% |
| final | 0.689% | 2.979% |

这是参与校正的稀疏重建上的自拟合诊断，非独立真值。修复帧的中位误差均下降，但有3帧的P90高于 corrected，其中023、035退化明显：

| 工作帧 | corrected 中位数 / P90 | final 中位数 / P90 |
| --- | ---: | ---: |
| 010 | 2.792% / 12.092% | 1.201% / 12.984% |
| 012 | 1.937% / 4.069% | 0.373% / 0.977% |
| 023 | 1.721% / 4.555% | 1.136% / 16.821% |
| 035 | 3.700% / 10.091% | 1.641% / 15.866% |

4帧 LingBot 与其 TSDF 回投 depth 的共同正值像素比值中位数分别为1.00134、0.99946、0.99926、0.99940，未见明显整帧尺度漂移；P90相对差异分别为1.691%、0.725%、3.304%、2.857%，但局部仍有大差异。未标记帧同样存在残余误差，例如004仅24个共同锚点、final 中位误差约57.1%，006的P90约72.1%。这说明现有检测和修复不能保证每帧准确，需保留逐帧审查能力。

此次交付保留原检测算法与默认阈值，以可关闭的后处理方式接入。没有加入自动质量门控、追加深度 BA、全量529张验证或下游训练评估。

## 测试和证据

```bash
source /opt/conda/bin/activate
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests
```

结果为 **662 passed，5条已知依赖警告，47.73秒**。覆盖普通／双鱼眼最终过滤、尺度校正和真实检测、完整帧名映射、crop/resize 像素中心、实际 Open3D 平面融合与Z回投、LingBot 接口、开关与依赖延迟加载、缓存失效及现有 CUDA BAE 回归。真实推理由本次67张端到端验证另行覆盖。

所有真实产物根目录：`/kiri/tmp/ffba_pinhole_depth/kiriengine_67_20261020/`。

- 最终稀疏模型：`refined_gluemap_aba/`。
- 完整最终 depth：`depth_postprocess/final_depth/depth_npy/`。
- 分阶段结果和逐帧来源：`depth_postprocess/summary.json`、`provenance.json`、`frame_mapping.json`、`manifest.json`。
- 同一次 BA 的过滤前后快照与不变性证据：`verification/final_filter_01/`。
- 独立验收报告和脚本：`verification/acceptance/kiriengine_67_acceptance.json`、`verify_kiriengine_67.py`。
- 冻结配置、实现压缩包、执行日志与哈希复核：`verification/acceptance/`。

原始执行控制记录仍在 `/tmp/ffba_kiriengine_67_20261020/`。独立报告 `passed: true` 表示契约、阈值和产物完整性通过，不表示对重建真值或每帧质量的认证。
