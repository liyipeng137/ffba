# Agent 工作指南

本文件适用于整个仓库；若子目录有更近的 `AGENTS.md`，按其范围补充或覆盖。当前用户的明确指示优先于本文件。格式参考 [AGENTS.md](https://agents.md/)。

## 项目与阅读顺序

FeedForwardWithBA（FFBA）将 Pi3X 前馈预测或已有相机初值，与 SIFT、VGGSfM／LoMa 和 BAE 结合，输出 COLMAP 稀疏模型。支持普通 pinhole 图片和双鱼眼输入；普通图片完成重建后，`run_depth.py` 提供前馈 depth 校正修复和手动 Pi3X 全局 depth 两条独立流程。

普通图片通过 `initialization.feedforward.model` 或 `--ff_provider` 选择 `pi3x / solv3r / vggt_omega`，默认 Pi3X。
SOLV3R 使用全图 Offline、默认64次更新，直接复用FFBA low，稀疏重建使用 ray-fitting pose 和共享内参。
SOLV3R没有独立预处理或long_side配置；输入由stage1_downscale_n/stage1_multiple控制，multiple须为14的倍数。
low/high已裁切到相同视场，K仅按low→high比例映射，不能再重复扣crop偏移。
原始 depth/confidence 保存在 `solv3r_initialization/`。筛帧后用保留工作图名导出到 `pred_depth/{depth_npy,depth_u16,depth_vis}/`，独立后处理读取该标准输出及对应的初始 low/high K。
用于匹配的 `state.raw_depth` 仍为空，VGGSfM 的分组回退必须明确记录。

开始任务时先检查 `git status --short --branch`，保留用户已有改动。阅读 [README.md](README.md) 对应章节及对应的普通图片或双鱼眼默认配置，再查看本次涉及的模块与测试。当前代码和配置是实现事实；`docs/`、`.ai/plan/`、`.ai/summary/` 和旧交接记录用于理解背景，实验方案不能直接视为已实现功能。

## 环境与常用命令

本机仓库为 `/kiri/ffba`，默认按用户约定激活已有环境：

```bash
source /opt/conda/bin/activate
cd /kiri/ffba
python run.py --help
```

`--help` 只解析配置，不加载 torch 或模型。完整 GPU 流程复用已配置的 Pi3X、DINO、PyCOLMAP／pygluemap、PyPose／BAE 等依赖。根 `requirements.txt` 保留有较旧的 torch 固定版本；先检查实际环境和所需组件，不要用它直接覆盖现有 GPU 环境。可选依赖另见 `requirements-depth.txt`、`requirements-dualfisheye.txt`、`requirements-sky.txt` 和对应第三方目录。

普通图片运行示例（执行重建任务时替换输入和输出路径）：

```bash
python -u run.py \
  --dataset /path/to/images \
  --output_dir /kiri/tmp/ffba/new_run \
  --prior_provider loma --input_order ordered
```

- S 固定为 SIFT，`prior.provider` 选择 `vggsfm` 或 `loma`。普通图片默认 `vggsfm + ordered`。
- 新增 prior 时，在 `ffba.config.PRIOR_PROVIDERS` 注册名称，并在 `ffba/refinement.py` 接入对应的匹配实现。
- `--prior_transforms_json /path/to/transforms.json` 导入 Nerfstudio pose/K 作为初值，跳过 Pi3X，不生成前馈 depth；BA 仍会更新相机。
- 双鱼眼从 `run_dualfisheye.py` 启动，默认双鱼眼图片和全景方案。通过 `--config configs/dualfisheye_insv.yaml` 等预设选择其他输入或采集方案。
- CUDA 前馈入口在导入 torch／GPU 管道前设置默认 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:1024`，保留外部显式设置。维持两个重建入口的导入顺序；自定义 Python 编排也应先调用 `ffba.runtime.configure_pi3x_cuda_allocator(args)`。
- Pi3X 仍 OOM 时可在实验配置中增大 `input.stage1_downscale_n`，减少前馈尺寸；记录实际值，不能把分辨率改变隐藏在质量对照中。

## 正式入口与模块归属

| 位置 | 职责 |
| --- | --- |
| `run.py`、`config.yaml` | 普通图片重建入口与默认配置，`run.sh` 向其转发参数 |
| `run_dualfisheye.py`、`configs/dualfisheye.yaml` | 双鱼眼 rig 重建入口与默认配置 |
| `run_depth.py`、`configs/depth.yaml`、`ffba/depth/` | 独立的 `postprocess` 和 `global` 深度管道及默认配置 |
| `ffba/config.py`、`ffba/dualfisheye/config.py`、`ffba/reconstruction_config.py` | 两个重建入口各自的 schema/CLI，以及共用字段、校验和审计输出 |
| `ffba/pipeline.py` | 普通图片流程调度 |
| `ffba/initialization/`、`ffba/types.py` | 图片与 DINO、Pi3X／pose 导入、子集划分、Sim3 对齐、Stage A 状态 |
| `ffba/initialization/solv3r.py`、`feedforward/solv3r/` | SOLV3R全图初始化适配、复用low及low→high K映射、low网格诊断导出及固定版本推理源码 |
| `ffba/matching/` | SIFT、候选对与分组、VGGSfM、LoMa、观测合并 |
| `ffba/refinement.py`、`ffba/refinement_config.py` | Stage B 编排及后端配置适配 |
| `ffba/reconstruction/` | 数据库、三角化、SelectTrack、过滤、BAE 和 matrix-free 求解适配 |
| `ffba/dualfisheye/` | 输入／标定、十视图准备、初始化、匹配、rig BAE、导出 |
| `ffba/depth/` | depth 校正、错层检测、融合准入、TSDF、回投、LingBot |
| `ffba/masks.py`、`ffba/sky.py` | 人物／天空语义与统一有效 mask |
| `ffba/reporting/` | 统计与产物导出 |
| `tests/` | 本项目回归测试 |

普通图片最终模型在 `<output_dir>/refined_gluemap_aba/`，主要报告为 `refine_stats.json`、`final_point_filter.json` 和 `pipeline_run_summary.json`；双鱼眼模型在 `<output_dir>/reconstruction/sparse/`，报告为 `reconstruction/refinement_report.json` 和顶层 `summary.json`。普通 depth 后处理产物在独立命令的 `--output` 目录，以 manifest／summary 中的状态和来源为准。

新逻辑放进对应 `ffba/` 模块，保持现有代码风格与可选依赖的延迟加载。`ffba/api.py` 是已有能力的导出层。`scripts/`、部分 `utils/` 及 `algos/lingbot_depth_refine.py` 包含独立工具或兼容入口，不要在兼容脚本中重复实现正式算法。第三方适配优先放在本项目模块；确需修改 `third_party/` 时检查实际导入路径，避免改到未使用的副本。

## 配置修改

- 普通图片、双鱼眼和深度默认值分别来自 `config.yaml`、`configs/dualfisheye.yaml` 和 `configs/depth.yaml`。各入口的 `--config` 接受对应的局部覆盖。普通图片 CLI 的 `ff_provider/prior_provider/input_order` 优先。
- SOLV3R 参数位于 `initialization.feedforward.solv3r`，权重只读取明确本地文件或已有离线缓存；不要改回机器相关的源码路径。原始解码结果与共享 K 反投影点图不是同一几何，不得混称。SOLV3R模型内部编码器不能替代现有DINO检索。
- `run.py` CLI 包含 `--config`、`--dataset`、`--output_dir`、`--prior_transforms_json`、`--input_order`、`--ff_provider` 和 `--prior_provider`。双鱼眼 CLI 只接受 `--dataset`、`--output_dir` 和 `--config`。手动全局 depth CLI 仅暴露输入／输出路径、`--config` 和 `--stage`；算法使用 `global_depth`，设备复用 `runtime.device`。不恢复历史散落的算法 CLI 开关。
- 新增重建配置时同步所属默认 YAML、配置模块的 `FIELDS` 和必要校验，两个入口共用的字段在 `SHARED_FIELDS` 定义，再接入相关配置适配（普通 refinement 为 `ffba/refinement_config.py`）及运行模块。补配置传递测试；避免新增独立硬编码默认值。
- 未知字段、重复键、类型和范围错误应在模型加载前明确报错。`resolved_config.yaml` 是带运行元数据的审计输出，不作为输入覆盖文件。

## 数据与几何约定

- 跨 RGB、depth、mask、排除名单和 COLMAP 模型，以完整 `image.name`（含相对子目录）关联。不同数据库的同一图片可能有不同 ID；过滤后的 ID 可能不连续，不能将排序位置或文件名数字当作 ID。
- 保持既有 ID 与数组映射契约。例如普通 refinement 的 SIFT 来源统计用原 `image_id - 1` 特征槽位；逐轮删帧后不能压缩该数组或重编号。检查具体调用方后再修改映射。
- 普通 `extrinsic`／COLMAP `cam_from_world` 是 world-to-camera；相机中心不是其平移向量。双鱼眼需同时遵守 rig、frame、sensor 的变换约定。
- 几何、采样和回投遵守各模块的 COLMAP 像素中心及 resize/crop 约定；新增转换时核对已有 helper 和测试，避免重复添加／遗漏半像素偏移。
- depth 是相机坐标的 Z，使用重建场景单位，没有外部尺度约束时不是米制。float32 NPY 为主输出；兼容 uint16 PNG 编码为 depth×1000，可能截断大值。初始 depth 映射到工作网格需使用初始 low/high K，而融合和回投使用最终 BA pose/K。
- `feature_masks` 的255表示有效像素；人物／天空语义 mask 的255表示对应语义。沿用组合与膨胀规则，避免反转含义。

## 当前重建行为

- 唯一正式 BA 后端为 BAE，处理真实 tracks；默认三轮 refinement、每轮20次优化。普通图片仅最后一轮执行原有逐级 post-BA 观测清理；双鱼眼每轮 BA 后过滤观测，最终轮另做像素复检。保留各模式自己的几何约束，不把普通图片逻辑直接套到 rig。
- 普通图片的 `refinement.final_min_tri_angle`／`max_point_distance_ratio` 与双鱼眼的同名 `dualfisheye.*` 分别控制最终1°复检和10D裁切，设0可独立关闭。它们只在全部 BA／观测清理后执行；双鱼眼另包含物理镜头观测去重。
- `D = 2 * P90(norm(C - coordinatewise_median(C)))`；距离为到最近注册光心的距离。双鱼眼按物理镜头光心去重，不按十个虚拟视图重复计数。10D是范围启发式，不是异常点真值或米制阈值。
- 普通图片 `refinement.drop_zero_observation_frames` 默认关闭。开启后每轮 BA／该轮观测清理后永久移除零3D观测的单图 image/frame，再进入下一轮；保留仍有1条观测的帧。最终点过滤后不额外删帧，因此最终仍可能新产生零观测帧。
- 双鱼眼当前默认 `pinhole_size: 1024`、固定工作 K、十视图绑定 rig；改变投影尺寸、FOV、源标定或外参优化范围会改变重建条件，需明确记录并使用对应测试。
- SOLV3R仅用于普通图片初始化；双鱼眼要求Pi3X，手动全局depth入口不受该前馈来源选项影响。已有pose输入始终跳过前馈模型。Pi3X allocator默认值不注入其他前馈来源；OOM不得静默触发分块或降分辨率。
- 普通图片默认关闭人物和天空分割，双鱼眼默认开启人物分割、关闭天空分割。深度处理由独立入口启动。具体默认值以当前 YAML 为准，修改默认行为时同步 README 和相关验证。

## Depth 后处理边界

正式顺序为：最终稀疏模型 → 校正前馈 depth／错层检测 → 融合准入 → 可信帧 TSDF → 被排除帧回投 → LingBot 修复 → 合并最终 depth。使用 `run_depth.py postprocess --ffba_output <run> --output <depth_out>`。

- 准入状态为 `trusted/rejected/unknown`，只有 trusted 可以融合。默认8×8网格至少8格，即 `min_grid_coverage: 0.125`；其余锚点／残差阈值及 TSDF 参数见 YAML。
- 准入开启时，实际融合／修复名单是 `admission/exclude_frames.txt`；`correction/layering_frames.txt` 只是原错层检测名单。不能混用；核对 TSDF 的实际融合名单和 `.fusion.json`。
- 正式管道缺失几何引导、空几何或修复结果不完整时会报错；历史529实验的仓库外“跳过无引导帧”脚本不是已实现的正式能力。
- 缓存绑定输入、模型、配置和实现身份。改变条件或有未完成产物时使用新目录，不能通过删除失败标记或伪造完成状态复用结果。

手动全局 depth 使用 `run_depth.py global --ffba_output <run> --output <new_run>`，或显式 `--refined` 与 `--image`；具体见 [使用说明](docs/global_depth.md)。它读取最终 BA pose/K 和对应 RGB，按共视分块运行本仓库 vendored Pi3X，仅使用离线已有权重，不自动下载、不改变 SfM 结果。默认块大小64、context16、长边504；主交付是精校正后的 Pi3X 整图 depth，原始前馈块、尺度校正、诊断、可选mesh与导出有各自记录。

- `global_depth` 和 `depth_postprocess` 的默认值来自 `configs/depth.yaml`。字段及范围校验在 `ffba/depth/config.py`，全局 depth 复用其中的尺度校正和 LingBot 选项。
- 质量检查以诊断为主：证据不足、低覆盖、局部边缘误差和较差P90仅 warning，保留该帧与全部有限正 depth。仅无任何有限正depth的空图与证据充分的大范围偏移可排除；两类都计入 `max_drop_ratio`，默认合计不超过注册帧数的5%。大范围检查默认相对偏差阈值0.20、异常比例0.60、最低广泛证据覆盖0.50；不得通过裁掉警告像素、忽略空图或静默丢帧来满足预算。
- `pixel_threshold` 使用前馈网格像素，生产诊断根据 `global_depth.long_side` 换算；不按原始高分辨率图像直接套用2像素阈值。median/P90、support、coverage等保留为诊断参数。
- `global_depth.tsdf.enabled` 默认 `true`，mesh是用于检查分层与形状的可选评估产物；不回投替换主depth，不执行强制二次QC或三轮重融合。关闭TSDF且关闭repair时，不应校验／加载Open3D。深度范围仅影响诊断与TSDF，不能截断主NPY。
- `global_depth.repair.enabled` 默认 `false`，此时不能校验／加载 LingBot 权重或运行时。开启后复用 `depth_postprocess.lingbot.*`，修复候选仍按大范围偏移规则检查，来源必须记录。
- `--from_corrected <DIR>` 读取与最终BA全图网格匹配的已精校正 `depth_npy`，在新输出目录跳过Pi3X、块标定和再次尺度校正，不需要Pi3X权重；重新做错层诊断、QC、可选mesh和导出。只hash并读取源NPY，不改原失败目录、缓存或失败标记。
- 主输出 `global_depth/depth_npy/` 为最终 BA 场景单位的 float32 camera-Z，仅非有限或非正值置0；`global_depth/valid_mask/` 中255表示有限正depth，不因缺少邻帧支持而裁掉像素。兼容 uint16 使用 depth×1000，大于65.535会饱和；NPY 为主输出。可视化使用逐帧P2–P98与TURBO，不能按伪彩色图的颜色直接比较跨帧绝对尺度。

## 验证与实验

```bash
source /opt/conda/bin/activate
python run.py --help
python run_dualfisheye.py --help
python -m pytest -q tests/test_pipeline_config.py  # 配置改动的针对性检查示例
python -m pytest -q tests                         # 本项目完整回归
```

根据改动选择 `tests/test_depth_*`、`test_dualfisheye_*`、`test_bae_*`、`test_zero_observation_*` 等针对性测试；影响公共几何、配置或后端时完成完整回归。单纯文档改动检查事实、路径、命令和 `git diff --check` 即可，不必为此启动 GPU 全流程。不要从仓库根不加范围运行 pytest，以免混入第三方自带的独立测试环境。CPU 单测不能替代真实 GPU 流程或质量验证；报告实际命令及范围，不在本文件固化测试总数。

真实实验使用新的仓库外输出目录（如 `/kiri/tmp/ffba/<experiment>`），保留输入、基线、配置、日志、失败状态和关键快照。先检查已有进程，避免重叠占用 GPU 或误停其他任务；清理仅针对任务明确涉及的产物。数据集、模型权重、缓存和重建输出不提交到仓库。

质量对照固定输入、初始化、匹配、mask、分辨率和 BA 预算，明确唯一实验变量；同输入 BAE 重复运行也可能波动。按图片名／观测身份比较，不用 Point3D ID 假定同一点；同时看覆盖、误差、位姿及局部变化。参与拟合的残差是自一致性指标，不能当作独立真值或高斯训练质量保证。

## 进一步阅读

- [README.md](README.md)：当前用法、输入边界、输出及依赖。
- [普通图片后处理验证](docs/pinhole_depth_postprocess_2026-10-20.md)、[181融合准入](docs/depth_fusion_admission_2026-10-20.md)、[529逐轮零观测帧对照](docs/zero_observation_frames_529_2026-10-20.md)。
- [手动全局 depth](docs/global_depth.md)：最终 BA 模型上的 Pi3X 分块、尺度校正、整图保留、大范围偏移检查及可选TSDF。
- [双鱼眼 rig 设计](.ai/plan/dualfisheye_rig_design.md)、[双鱼眼实验索引](docs/dualfisheye_experiments.md)。
- [2026-10-19交接](docs/agent_handoff_2026-10-19.md)和 [legacy流程](docs/legacy_pipeline.md)：仅作历史背景，部分方案和限制已被后续实现替代。

历史文档中的 `/kiri/tmp/...` 是当时的产物位置，可能已经清理；先检查存在性，不将它们作为源码或运行的必备输入。
