# Agent 工作指南

本文件适用于整个仓库；若子目录有更近的 `AGENTS.md`，按其范围补充或覆盖。当前用户的明确指示优先于本文件。格式参考 [AGENTS.md](https://agents.md/)。

## 项目与阅读顺序

FeedForwardWithBA（FFBA）将前馈预测或已有相机初值与 SIFT、VGGSfM／LoMa 和 BAE 结合，输出 COLMAP 稀疏模型。支持普通 pinhole 图片和双鱼眼输入。普通图片完成重建后，`run_depth.py` 从工作 RGB 运行 Depth Pro 2，并用最终稀疏模型对齐深度尺度。

普通图片通过 `initialization.feedforward.model` 或 `--ff_provider` 选择 `pi3x / solv3r / vggt_omega`，默认 Pi3X。
SOLV3R 使用全图 Offline、默认64次更新，直接复用FFBA low，稀疏重建使用 ray-fitting pose 和共享内参。
SOLV3R没有独立预处理或long_side配置；输入由stage1_downscale_n/stage1_multiple控制，multiple须为14的倍数。VGGT-Omega必须使用`input.stage1_multiple: 16`。
low/high已裁切到相同视场，K仅按low→high比例映射，不能再重复扣crop偏移。
原始 depth/confidence 保存在 `solv3r_initialization/`。筛帧后用保留工作图名将初始化诊断深度导出到 `pred_depth/{depth_npy,depth_u16,depth_vis}/`。
用于匹配的 `state.raw_depth` 仍为空，VGGSfM 的分组回退必须明确记录。

开始任务时先检查 `git status --short --branch`，保留用户已有改动。阅读 [README.md](README.md) 对应章节及对应的普通图片或双鱼眼默认配置，再查看本次涉及的模块与测试。当前代码和配置是实现事实；`docs/`、`.ai/plan/`、`.ai/summary/` 和旧交接记录用于理解背景，实验方案不能直接视为已实现功能。

## 环境与常用命令

在当前仓库根目录工作。完整 GPU 流程复用已配置的 Pi3X、DINO、PyCOLMAP／pygluemap、PyPose／BAE，不要改用另一套环境。主流程的 `pygluemap` 只提供 SelectTrack，不依赖 `ceres-solver` 或 `pyceres`；独立 GlueMap demo 的 Ceres 构建不要接回这两个重建入口。根 `requirements.txt` 保留有较旧的 torch 固定版本；先检查实际环境和所需组件，不要用它直接覆盖现有 GPU 环境。可选依赖另见 `requirements-depth.txt`、`requirements-dualfisheye.txt`、`requirements-sky.txt` 和对应第三方目录。

```bash
python run.py --help
```

`--help` 只解析配置，不加载 torch 或模型。

普通图片运行示例（执行重建任务时替换输入和输出路径，输出放在仓库外）：

```bash
python -u run.py \
  --dataset /path/to/images \
  --output_dir /path/to/new_run \
  --prior_provider loma --input_order ordered
```

- S 固定为 SIFT，`prior.provider` 选择 `vggsfm` 或 `loma`。普通图片默认 `vggsfm + ordered`。
- 新增 prior 时，在 `ffba.config.PRIOR_PROVIDERS` 注册名称，并在 `ffba/refinement.py` 接入对应的匹配实现。
- `--prior_transforms_json /path/to/transforms.json` 导入 Nerfstudio pose/K 作为初值，跳过所选前馈模型，不生成前馈 depth；BA 仍会更新相机。
- 双鱼眼从 `run_dualfisheye.py` 启动，默认双鱼眼图片和全景方案。通过 `--config configs/dualfisheye_insv.yaml` 等预设选择其他输入或采集方案。
- 仅 Pi3X 的 CUDA 入口在导入 torch／GPU 管道前设置默认 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:1024`，保留外部显式设置。SOLV3R、VGGT-Omega、CPU 和已有 pose 输入不注入。维持两个重建入口的导入顺序；自定义 Python 编排也应先调用 `ffba.runtime.configure_pi3x_cuda_allocator(args)`。
- Pi3X 仍 OOM 时可在实验配置中增大 `input.stage1_downscale_n`，减少前馈尺寸；记录实际值，不能把分辨率改变隐藏在质量对照中。

## 正式入口与模块归属

| 位置 | 职责 |
| --- | --- |
| `run.py`、`config.yaml` | 普通图片重建入口与默认配置，`run.sh` 向其转发参数 |
| `run_dualfisheye.py`、`configs/dualfisheye.yaml` | 双鱼眼 rig 重建入口与默认配置 |
| `run_depth.py`、`ffba/depth/` | 普通图片的独立 Depth Pro 2 推理、深度尺度对齐及通用 COLMAP 几何工具 |
| `ffba/config.py`、`ffba/dualfisheye/config.py`、`ffba/reconstruction_config.py` | 两个重建入口各自的 schema/CLI，以及共用字段、校验和审计输出 |
| `ffba/pipeline.py` | 普通图片流程调度 |
| `ffba/initialization/`、`ffba/types.py` | 图片与 DINO、Pi3X／pose 导入、子集划分、Sim3 对齐、Stage A 状态 |
| `ffba/initialization/solv3r.py`、`feedforward/solv3r/` | SOLV3R全图初始化适配、复用low及low→high K映射、low网格诊断导出及固定版本推理源码 |
| `ffba/matching/` | SIFT、候选对与分组、VGGSfM、LoMa、观测合并 |
| `ffba/refinement.py`、`ffba/refinement_config.py` | Stage B 编排及后端配置适配 |
| `ffba/reconstruction/` | 数据库、三角化、SelectTrack、过滤、BAE 和 matrix-free 求解适配 |
| `ffba/dualfisheye/` | 输入／标定、十视图准备、初始化、匹配、rig BAE、导出 |
| `ffba/masks.py`、`ffba/sky.py` | 人物／天空语义与统一有效 mask |
| `ffba/reporting/` | 统计与产物导出 |
| `tests/` | 本项目回归测试 |

普通图片最终模型在 `<output_dir>/refined_gluemap_aba/`，主要报告为 `refine_stats.json`、`final_point_filter.json` 和 `pipeline_run_summary.json`。双鱼眼模型在 `<output_dir>/reconstruction/sparse/`，报告为 `reconstruction/refinement_report.json` 和顶层 `summary.json`。单目深度产物和尺度诊断写入独立命令的 `--output` 目录。

新逻辑放进对应 `ffba/` 模块，保持现有代码风格与可选依赖的延迟加载。`ffba/api.py` 是已有能力的导出层。`scripts/` 和部分 `utils/` 包含独立工具。第三方适配优先放在本项目模块。确需修改 `third_party/` 时检查实际导入路径，避免改到未使用的副本。

## 配置修改

- 普通图片和双鱼眼重建默认值分别来自 `config.yaml` 和 `configs/dualfisheye.yaml`。两个重建入口的 `--config` 接受对应的局部覆盖。普通图片 CLI 的 `ff_provider/prior_provider/input_order` 优先。
- SOLV3R 参数位于 `initialization.feedforward.solv3r`，权重只读取明确本地文件或已有离线缓存；不要改回机器相关的源码路径。原始解码结果与共享 K 反投影点图不是同一几何，不得混称。SOLV3R模型内部编码器不能替代现有DINO检索。
- 默认 YAML 里的 `retrieval.dinov3_model_dir` 和 `prior.vggsfm.weights` 是本地路径。换机器时改成实际文件或目录；`dinov3_model_dir: null` 才使用 Hugging Face。`sky.model_dir` 是本地 `skyseg.onnx`，不会自动下载。不要把这些路径当成可移植默认值。
- `run.py` CLI 包含 `--config`、`--dataset`、`--output_dir`、`--prior_transforms_json`、`--input_order`、`--ff_provider` 和 `--prior_provider`。双鱼眼 CLI 只接受 `--dataset`、`--output_dir` 和 `--config`。深度入口接受最终模型和工作 RGB、输出路径及 Depth Pro 2 运行参数。
- 新增重建配置时同步所属默认 YAML、配置模块的 `FIELDS` 和必要校验，两个入口共用的字段在 `SHARED_FIELDS` 定义，再接入相关配置适配（普通 refinement 为 `ffba/refinement_config.py`）及运行模块。补配置传递测试；避免新增独立硬编码默认值。
- 未知字段、重复键、类型和范围错误应在模型加载前明确报错。`resolved_config.yaml` 是带运行元数据的审计输出，不作为输入覆盖文件。

## 数据与几何约定

- 跨 RGB、depth、mask、排除名单和 COLMAP 模型，以完整 `image.name`（含相对子目录）关联。不同数据库的同一图片可能有不同 ID；过滤后的 ID 可能不连续，不能将排序位置或文件名数字当作 ID。
- 保持既有 ID 与数组映射契约。例如普通 refinement 的 SIFT 来源统计用原 `image_id - 1` 特征槽位；逐轮删帧后不能压缩该数组或重编号。检查具体调用方后再修改映射。
- 普通 `extrinsic`／COLMAP `cam_from_world` 是 world-to-camera；相机中心不是其平移向量。双鱼眼需同时遵守 rig、frame、sensor 的变换约定。
- 几何、采样和回投遵守各模块的 COLMAP 像素中心及 resize/crop 约定；新增转换时核对已有 helper 和测试，避免重复添加／遗漏半像素偏移。
- 对齐后的 depth 是最终 BA 场景单位的 camera-Z，float32 NPY 为主输出。兼容 uint16 PNG 编码为 depth×1000，可能饱和。稠密预测、融合和回投使用最终 BA 相机对应的工作图像素网格。
- `feature_masks` 的255表示有效像素；人物／天空语义 mask 的255表示对应语义。沿用组合与膨胀规则，避免反转含义。

## 当前重建行为

- 唯一正式 BA 后端为 BAE，处理真实 tracks；默认三轮 refinement、每轮20次优化。普通图片仅最后一轮执行原有逐级 post-BA 观测清理；双鱼眼每轮 BA 后过滤观测，最终轮另做像素复检。保留各模式自己的几何约束，不把普通图片逻辑直接套到 rig。
- 普通图片的 `refinement.final_min_tri_angle`／`max_point_distance_ratio` 与双鱼眼的同名 `dualfisheye.*` 分别控制最终1°复检和10D裁切，设0可独立关闭。它们只在全部 BA／观测清理后执行；双鱼眼另包含物理镜头观测去重。
- `D = 2 * P90(norm(C - coordinatewise_median(C)))`；距离为到最近注册光心的距离。双鱼眼按物理镜头光心去重，不按十个虚拟视图重复计数。10D是范围启发式，不是异常点真值或米制阈值。
- 普通图片 `refinement.drop_zero_observation_frames` 默认关闭。开启后每轮 BA／该轮观测清理后永久移除零3D观测的单图 image/frame，再进入下一轮；保留仍有1条观测的帧。最终点过滤后不额外删帧，因此最终仍可能新产生零观测帧。
- 双鱼眼当前默认 `pinhole_size: 1024`、固定工作 K、十视图绑定 rig；改变投影尺寸、FOV、源标定或外参优化范围会改变重建条件，需明确记录并使用对应测试。
- SOLV3R 仅用于普通图片初始化，双鱼眼要求 Pi3X。已有 pose 输入始终跳过前馈模型。Pi3X allocator 默认值只适用于 Pi3X，OOM 不得静默触发分块或降分辨率。
- 普通图片默认关闭人物和天空分割，双鱼眼默认开启人物分割、关闭天空分割。深度处理由独立入口启动。具体默认值以当前 YAML 为准，修改默认行为时同步 README 和相关验证。

## Depth 后处理边界

使用 `run_depth.py --ffba_output <run> --output <depth_out>`，或显式提供 `--refined` 与 `--image`。默认运行推理和对齐，使用新目录或空目录。输入为最终 COLMAP 稀疏模型和同网格、同尺寸、共享横向焦距的无畸变针孔工作图。完整 COLMAP 图名排序须对应实际采集顺序。

- 深度入口从 `third_party/ml-depth-pro-2` 加载固定版本。首次执行推理前运行 `git submodule update --init third_party/ml-depth-pro-2`，再在兼容环境中执行 `python -m pip install ./third_party/ml-depth-pro-2`。
- Depth Pro 2 使用最终的像素焦距 `fx`，默认模型 `depthpro2-h`、16 帧窗口和 4 帧重叠。`--align-only` 复用 `<output>/raw_depth/depth_npy/`，重新生成 `final_depth/` 和 `summary.json`。此模式下 `--refined` 可省略 `--image`。
- 两种模式都从至少有 8 个有效锚点的帧收集候选尺度，按 log 尺度中位数拟合全局正尺度，再应用到深度图。`--per-frame-align` 要求至少 50 个有效锚点且候选尺度在全局尺度的 `0.5×–2×` 范围内，其余帧回退到全局尺度。终端打印全局尺度、逐帧锚点数、候选／应用尺度和回退原因。
- 原始预测保存在 `raw_depth/depth_npy/`。主输出 `final_depth/depth_npy/` 为最终 BA 场景单位的 float32 camera-Z，无效值置 0。兼容 uint16 与可视化分别使用 `depth_u16/` 和 `depth_vis/`。
- `summary.json` 记录尺度、逐帧支持和误差。`run_depth.py` 暂停 LayerV2 错层检测，旧运行生成的 `layering_frames.txt` 是历史名单。
- TSDF 和回投是独立的几何工具。手动运行 `scripts/tsdf_colmap.py` 时，可用 `--exclude_frames <file>` 跳过指定名单中的帧。默认体素边长 `0.01`、SDF 截断距离 `0.03`，均采用 BA 场景单位。输出 mesh 按共享三角形边分组，按三角面数保留最大的三个连通分量。点云从 TSDF 体提取。

## 验证与实验

```bash
python run.py --help
python run_dualfisheye.py --help
python run_depth.py --help
python -m pytest -q tests/test_pipeline_config.py  # 配置改动的针对性检查示例
python -m pytest -q tests                         # 本项目完整回归
```

根据改动选择 `tests/test_depth_*`、`test_dualfisheye_*`、`test_bae_*`、`test_zero_observation_*` 等针对性测试；影响公共几何、配置或后端时完成完整回归。单纯文档改动检查事实、路径、命令和 `git diff --check` 即可，不必为此启动 GPU 全流程。不要从仓库根不加范围运行 pytest，以免混入第三方自带的独立测试环境。CPU 单测不能替代真实 GPU 流程或质量验证；报告实际命令及范围，不在本文件固化测试总数。

真实实验使用新的仓库外输出目录，保留输入、基线、配置、日志、失败状态和关键快照。先检查已有进程，避免重叠占用 GPU 或误停其他任务；清理仅针对任务明确涉及的产物。数据集、模型权重、缓存和重建输出不提交到仓库。

质量对照固定输入、初始化、匹配、mask、分辨率和 BA 预算，明确唯一实验变量；同输入 BAE 重复运行也可能波动。按图片名／观测身份比较，不用 Point3D ID 假定同一点；同时看覆盖、误差、位姿及局部变化。参与拟合的残差是自一致性指标，不能当作独立真值或高斯训练质量保证。

## 进一步阅读

- [README.md](README.md)：当前用法、输入边界、输出及依赖。
- [普通图片后处理验证](docs/pinhole_depth_postprocess_2026-10-20.md)、[181融合准入](docs/depth_fusion_admission_2026-10-20.md)、[529逐轮零观测帧对照](docs/zero_observation_frames_529_2026-10-20.md)。
- [旧 Pi3X 全局深度记录](docs/global_depth.md)和 [MoGe-3 实验](docs/moge3_depth_tsdf.md)供历史对照。
- [双鱼眼 rig 设计](.ai/plan/dualfisheye_rig_design.md)、[双鱼眼实验索引](docs/dualfisheye_experiments.md)。
- [2026-10-19交接](docs/agent_handoff_2026-10-19.md)和 [legacy流程](docs/legacy_pipeline.md)：仅作历史背景，部分方案和限制已被后续实现替代。

历史文档中的 `/kiri/tmp/...` 是当时的产物位置，可能已经清理；先检查存在性，不将它们作为源码或运行的必备输入。
