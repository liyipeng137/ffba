# FeedForwardWithBA

使用可选前馈模型（默认 Pi3X）或已有相机初值，结合 SIFT、VGGSfM / LoMa 和 BAE，生成 COLMAP 稀疏重建。
普通针孔图片使用 [run.py](run.py) 和 [config.yaml](config.yaml)。同步双鱼眼图片或 INSV 视频使用 [run_dualfisheye.py](run_dualfisheye.py) 和 [configs/dualfisheye.yaml](configs/dualfisheye.yaml)。
重建结束后，[run_depth.py](run_depth.py) 提供两条独立流程。`postprocess` 校正和修复已导出的前馈 depth，
`global` 使用最终 BA 相机和 RGB 生成 Pi3X 全局 depth。两者的默认参数位于 [configs/depth.yaml](configs/depth.yaml)。

## 普通图片运行方式

| 选择 | 配置 / CLI | 行为 |
| --- | --- | --- |
| VGGSfM prior | `--prior_provider vggsfm` | SIFT-first，固定抽稀 center，再运行 VGGSfM |
| LoMa prior | `--prior_provider loma` | LoMa-B，SIFT-guided 3/5/5，matching batch=2、extract batch=4、workers=4/4、CUDA cache |
| 有序输入 | `--input_order ordered` | SIFT 与 prior 允许真实时序召回，默认窗口 ±2 |
| 乱序输入 | `--input_order unordered` | 禁用 temporal pairs 和 LoMa 序号间隔偏好；VGGSfM 使用 DINO 内部调度顺序 |
| 有相机初值 | `--prior_transforms_json /path/to/transforms.json` | 导入 Nerfstudio pose / intrinsics，跳过前馈推理及初始深度生成 |
| 纯图片初值 | `--ff_provider {pi3x,solv3r,vggt_omega}` | 覆盖 `initialization.feedforward.model`。默认使用 ShortestPath + Pi3X + weighted iterative Sim3 对齐 |

SPV 的 S 固定使用 SIFT，P 由 `prior.provider` 选择。普通 pinhole 输入默认 `vggsfm + ordered`，所有组合均在 Stage A 提供 DINO 相似度；有序与乱序保持相同的前馈子集划分算法。
DINO 内部调度顺序只用于 center / owner 选择，不改变图片身份、数据库 ID，也不会给乱序输入添加 temporal pairs。

有序模式使用图片路径排序，或 transforms 的 `frames` 列表顺序；该顺序需要符合实际采集时序。
输入图片需满足当前公共尺寸要求。前馈模式保留 low/high 图片金字塔；先验 pose 模式保留原图工作分辨率。
先验 pose 是优化初值，BAE 后相机仍会更新；`bae.optimize_intrinsics` 控制内参优化。

529数据的[Pi3X／prior初始化对照](docs/prior_pose_529_comparison_2026-10-21.md)包含正式prior全流程及固定匹配实验：
prior改善有效帧覆盖和固定对应的极线一致性，共同观测的重投影残差略升；不将prior当作位姿真值。

Pi3X 的 CUDA 前馈入口默认在导入 torch／GPU 管道之前设置
`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:1024`，减少 Pi3X 的显存碎片问题，无需手动 export。
普通图片和双鱼眼均适用；CPU、已有 pose 输入不注入此默认值。
SOLV3R 与 VGGT-Omega 不注入 Pi3X 的 allocator 设置。
外部显式设置 `PYTORCH_CUDA_ALLOC_CONF` 或 `PYTORCH_ALLOC_CONF` 时保留原值（包括空串），
不会覆盖已有 allocator 配置。仅提供通用名时会将同一完整字符串映射到 CUDA 名，以兼容当前 PyTorch 2.8。
环境配置写入日志及 `resolved_config.yaml` 的
`run.pi3x_cuda_allocator`，不是算法配置项。
这是进程级设置，DINO、Pi3X 和后续同进程阶段共同使用；不在模型加载前后临时切换。
直接通过 Python 编排时，应在导入 torch 前调用 `ffba.runtime.configure_pi3x_cuda_allocator(args)`，
或者在启动新 Python 进程前设置该环境变量。
`max_split_size_mb` 用于 native allocator，不减少图片数、分辨率或模型精度，也不保证消除所有 OOM；
若仍不足，可调大 `input.stage1_downscale_n`。参数说明见 [PyTorch 2.8 CUDA 内存管理](https://docs.pytorch.org/docs/2.8/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)。
已在 RTX 4090 上用181张普通图片验证：`n=4`、120+66帧分批，自动设置1024后 Pi3X 前馈通过；
公开 allocator 统计确认设置生效，峰值 allocated 22.23 GiB、reserved 22.98 GiB。

### SOLV3R 前馈初始化（普通图片）

`initialization.feedforward.model` 支持 `pi3x`、`vggt_omega` 和 `solv3r`，默认仍为 `pi3x`。
SOLV3R 使用完整选定图片集共同求解，默认64次 solver calls，直接复用 FFBA 的 low 图片张量，
不经过 Pi3X 的子集划分或 Sim3 拼接。调用次数是网络隐状态更新次数，不是 BAE 的优化轮数。
内参由 vendored fork 的原始点图联合拟合：一个共享焦距、`fx=fy`、主点居中；pose 使用 ray fitting。
与 DINO 使用同一份 low，后端继续使用配对的 high 工作图；不重复读图、resize或crop。
输入尺寸统一由 `input.stage1_downscale_n / stage1_multiple` 控制，SOLV3R要求 `stage1_multiple`
是14的倍数。1440×1920原图在默认配置下得到350×476 low和1400×1904 high（宽×高）。
low/high已经具有相同的裁切视场，K通过原有low→high比例映射；默认放大4倍，不再扣裁切偏移。
图片选择、顺序和完整相对名称由 FFBA 统一提供，不重新调用模型包的目录排序。

可用 `configs/solv3r.yaml` 选择模型，也可用 `--ff_provider solv3r` 选择模型，并用实验 YAML 指定本地权重。

```yaml
initialization:
  feedforward:
    solv3r:
      checkpoint: /workspace/models/solv3r/solv3r.safetensors
      calls: 64
```

```bash
python run.py --config /path/to/solv3r_experiment.yaml \
  --dataset /path/to/images --output_dir /path/to/new_output \
  --ff_provider solv3r --prior_provider loma
```

权重也可以指定已有离线 Hugging Face 缓存中的模型 ID；该适配器不会自动下载 SOLV3R 权重。
旧实验配置中的 `initialization.feedforward.solv3r.long_side` 已移除，会被未知字段检查拒绝；
请删除该项，使用公共 low 图片配置。独立手动全局depth的 `global_depth.long_side` 不受影响。
推理源码固定为已验证 fork 的 `be27d290dce2b51826b26d9a7c50b14e43108d22`，位于
`feedforward/solv3r/`，来源及许可见该目录的 `VENDORED.md`；不依赖仓库外 `/workspace/solv3r`。

SOLV3R 与 Pi3X、VGGT-Omega 使用同一套前馈深度交付格式。按观测数筛帧后，`pred_depth/` 按保留的 COLMAP 工作图名写出
`depth_npy/frame_XXXXXX.npy`（float32，前馈场景单位）、`depth_u16/frame_XXXXXX.png`（深度乘 1000 编码，大于 65.535 个场景单位时饱和）
和 `depth_vis/frame_XXXXXX.png`（逐帧 P2–P98 TURBO 伪彩）。三种格式使用同一张 low 网格深度图。
置信度按保留帧的全局第 2 百分位过滤，通过置信度筛选的像素记录在 `pred_depth/confidence/`。导出成功后，`refine_stats.json` 中的 `depth_export.enabled` 为 `true`。
完成重建后可用 `run_depth.py postprocess --ffba_output <run> --output <new_dir>` 做尺度校正和修复。

`solv3r_initialization/` 继续按原图相对路径保存全部选中输入的未过滤 depth、原始 confidence 和 low→high 网格映射，供追溯。
稀疏匹配和 BA 使用 SOLV3R 的 pose/K。VGGSfM 的默认 `projected_overlap` 分组回退到 `sift_pose_dino`，LoMa 沿用自己的候选对。
双鱼眼使用专用的 Pi3X rig 初始化。

SOLV3R 不按参考 pose 丢弃图片，不保证 BAE 修复所有坏初值；没有真实3D观测的图片可能不参与 BA。
OOM 会明确失败，不自动切分图片或改变分辨率。初始相机与最终 BA 模型需分别检查。
VGGT-Omega 沿用已有分块适配，选择时需显式设置 `input.stage1_multiple: 16`。
复用low相对原独立完整图输入的245/529初始pose对照见[验证记录](docs/solv3r_low_input_comparison_2026-11-11.md)。

### 普通图片的最终点过滤与 depth 后处理

普通图片默认仅在最后一轮三角化时从实际工作RGB提取3D点颜色，供后续高斯初始化使用；
BA、轨迹筛选和最终点过滤保留这些颜色，最终COLMAP模型带RGB，后续导出的PLY也可保留RGB。
`refinement.final_extract_colors: false` 可跳过最后一轮提供工作RGB路径。
原生PyCOLMAP部分版本的三角化会忽略 `extract_colors: false`，因此不依赖该选项来避免前几轮读取工作图。
颜色统计对应最后一轮三角化观测，不在最终观测清理后额外重算；普通前馈与prior pose输入均适用。
实现原因、798项回归及529带色模型验证见[普通图片点颜色记录](docs/pinhole_point_colors_2026-10-22.md)。

普通图片在最后一轮 BA 和观测清理之后，增加一次最终三角化角复检，再做可关闭的距离裁切。
两项分别配置，设为0可独立关闭：

```yaml
refinement:
  final_min_tri_angle: 1.0
  max_point_distance_ratio: 10.0
```

角度检查使用剩余观测射线对的最大有效锐角；距离为点到最近注册相机光心的距离。
`D = 2 * P90(norm(C - coordinatewise_median(C)))`，大于 `10D` 的点整条删除。
普通图片使用各注册图片的真实光心，双鱼眼继续按物理镜头去重。
过滤不优化相机或保留点坐标；报告为 `final_point_filter.json`，最终模型仍位于
`refined_gluemap_aba/`。`tri_min_angle` 继续约束三角化阶段，与此最终复检分别生效。
距离裁切是场景范围限制，真实的远景点也可能被裁掉；需要保留远景时将距离项设为0。
最终点过滤同时适用于前馈与已有 pose 输入。

#### 独立校正前馈 depth

前馈 depth 的尺度不会随 BA 自动更新。`run_depth.py postprocess` 读取已完成的重建，并使用 [configs/depth.yaml](configs/depth.yaml) 中的校正、错层检测与融合准入参数。局部覆盖示例如下。

```yaml
depth_postprocess:
  mode: scalar # 也支持 affine / inv_affine
  fusion_admission:
    enabled: true
    min_anchors: 50
    min_shared_anchors: 50
    min_track_views: 3
    grid_size: 8
    min_grid_coverage: 0.125
    max_median_rel: 0.03
    max_p90_rel: 0.10
```

```bash
python run.py --dataset /path/to/images --output_dir /path/to/sfm
python run_depth.py postprocess --ffba_output /path/to/sfm \
  --output /path/to/depth_repair
```

流程为：最终稀疏模型 → 校正前馈 depth、运行原错层检测 → 独立检查粗 mesh 融合准入 →
仅融合准入帧做 TSDF → 将粗 mesh 投回被排除帧的最终位姿 → LingBot-Depth 修复这些帧 →
合并全体保留图片的最终 depth。准入帧使用尺度校正结果，被排除帧使用 LingBot 结果；
没有被排除帧时跳过 TSDF、回投和模型加载。
后处理不继续修改 BA 位姿、内参或稀疏点。

后处理的 `fusion_admission.enabled` 默认是 `true`。准入检查不再拟合尺度，直接比较校正后 camera-Z depth 与最终稀疏点的相机 Z，
相对残差为 `abs(depth_corrected - Z_final) / Z_final`。有效锚点按不同稀疏点计数，
要求观测关联双向一致，且 depth 与 Z 均在同一 `depth_min/max` 范围内。
默认要求至少50个锚点、8×8全图网格中至少8格有锚点（8/64，即0.125），以及残差 median ≤3%、P90 ≤10%。
共享支持另要求至少50个锚点分别在至少3个未被原错层检测排除的帧中有效可见（含本帧）。
该计数在原 peer 排除名单固定后重新计算，不使用旧检测记录中可能过时的 `observed`；
它不随本次新增的准入排除结果递归重算。

每帧记录三种状态：`trusted` 为全部准入条件通过；`rejected` 为原 peer 检出错层或残差超限；
`unknown` 为没有明确拒绝项、但缺少 depth、锚点、共享支持或网格覆盖。
后两种都不能参与粗 mesh 融合，也都进入后续修复名单。准入没有排除比例上限，
不会为了保留一定比例而放行；若没有任何准入帧，管道会报错并保留准入报告。
原 peer 检测的算法、阈值及比例上限保持独立。将 `fusion_admission.enabled: false`
可恢复仅按原 peer 名单融合和修复的行为。
这些指标衡量对最终稀疏几何的自一致性，不是独立真值；锚点覆盖不到的区域仍可能分层，
`unknown` 也不等同于已经证实 depth 错误。

输入使用 `pred_depth/` 中已作置信度过滤的原始前馈 depth，并用初始 low/high 内参映射到工作
RGB 的像素网格，包含 resize/crop 的偏移，避免只按尺寸拉伸。图像身份按 COLMAP 名称关联，
保留被低观测过滤后不连续的帧编号；若启用了人物／天空有效 mask，也用于排除 dense 几何中的
这些像素。TSDF、回投和 LingBot 使用最终 BA 的相机位姿及内参。

产物写入深度命令的 `--output` 目录。

```text
input_depth/depth_npy/            # 映射到工作图网格的输入
correction/depth_scaled/          # 初步校正的全部 depth
correction/layering_frames.txt    # 仅原 peer 错层名单，不含新增准入排除帧
admission/exclude_frames.txt      # 准入开启时最终融合排除及修复名单
admission/trusted_frames.txt      # 可以参与粗 mesh 融合的帧
admission/rejected_frames.txt     # 明确拒绝项对应帧
admission/unknown_frames.txt      # 支持不足等尚不能判定的帧
admission/per_frame_admission.csv # 锚点数、覆盖、残差、状态及原因
admission/summary.json            # 准入阈值、逐帧记录及汇总
geometry/mesh.ply                 # 有被排除帧时生成的准入帧 TSDF mesh
projected_depth/                  # 仅被排除帧的几何回投
lingbot_depth/                    # 仅被排除帧的 LingBot 结果
final_depth/depth_npy/            # 完整最终 depth，float32，为后续使用的主输出
final_depth/depth_u16/            # 兼容 PNG：scene depth * 1000，uint16 会截断大值
final_depth/depth_vis/            # 预览
frame_mapping.json / provenance.json # 名称、像素网格及逐帧输出来源
summary.json / manifest.json     # 分阶段结果、配置和输入／输出校验
```

关闭准入时不生成 `admission/`，最终排除及修复名单使用 `correction/layering_frames.txt`。
顶层 `summary.json` 的 `outputs.fusion_exclude_frames` 记录实际使用的名单。

depth 表示相机坐标的 Z，尺度跟随最终稀疏模型；没有外部尺度约束时不是绝对米制。
TSDF 优先融合 float32 NPY，避免 uint16 在65.535场景单位以上饱和。`depth_min/max`、
`tsdf.voxel_length/sdf_trunc` 均使用该场景单位，可在深度配置的 `depth_postprocess` 下调整。
`detector` 保留原自适应检测阈值和坏帧比例上限，`lingbot.model` 可指定模型名、本地 checkpoint 文件
或包含 `model.pt` 的目录。
额外需要 Open3D（`python -m pip install -r requirements-depth.txt`）和已安装依赖的
`third_party/lingbot-depth`；首次需要修复坏帧时会加载配置的模型权重。
这条流程读取普通 pinhole 重建导出的 `pred_depth/`。`prior_transforms_json` 初值或仅有 SOLV3R 原始诊断的旧运行，可使用下文的全局 depth 入口。

缓存绑定最终模型、输入 depth/RGB、有效 mask、初始网格映射、配置、实现文件及本地已解析的
LingBot 权重；完整命中会复用，不联网检查远端模型是否更新，切换远端版本时应使用明确的新模型标识／目录。
改变输入／配置或留下未完成输出时，应使用新目录。缺失 depth、空几何、坏帧无回投支撑或缺失
修复结果会报错，不会悄悄退回旧 depth 并标记完成。错层检测与修复仍需结合实际数据检查，
单靠输出完整性不能证明重建质量提高。

已有工作图网格上的 depth 可用统一入口单独运行：

```bash
python run_depth.py postprocess --refined /run/refined_gluemap_aba \
  --coarse /run/coarse --depth /path/to/aligned_depth \
  --image /run/images --output /path/to/new_depth_postprocess
```

输入可包含 `depth_npy/` 或 `depth_u16/`，也可直接指定放置 NPY／PNG 的目录；NPY 始终优先。
显式输入低分辨率 depth 时，用 `--source_geometry` 提供以 COLMAP 图片名为键的初始 `low_intrinsic/high_intrinsic` JSON。
`--ffba_output` 自动从 `intrinsics_refine_inputs.npz` 读取对应内参，并使用重建的有效 mask。对于仅保存初始 high K 的旧产物，按记录的同视场金字塔比例恢复 low K。
实际使用的映射保存在后处理目录的 `source_geometry.json`。
需要单步检查时，`python -m ffba.depth.correct` 运行尺度校正和错层检测，
`python -m ffba.depth.correction`、`python -m ffba.depth.layering` 分别运行其中一步。
`python -m ffba.depth.diagnostics` 生成稀疏锚点与位姿一致性报告。
Python 调用方可以从 `ffba.depth.correction` 导入尺度拟合函数，从 `ffba.depth.colmap` 导入相机与模型读写函数。
已有 mesh 或点云需要单独回投时，可使用 `scripts/reproject_bad_frames_lingbot_depth.py`。

已有校正 depth 时，可先单独生成准入名单，再交给 TSDF；以下深度范围仅作示例，
应与尺度校正及后续融合使用的范围一致：

```bash
python -m ffba.depth.admission --refined /run/refined_gluemap_aba \
  --depth /run/correction/depth_scaled \
  --exclude_frames /run/correction/layering_frames.txt \
  --output /run/new_admission --depth_min 0.1 --depth_max 20

python scripts/tsdf_colmap.py --colmap /run/refined_gluemap_aba \
  --depth /run/correction/depth_scaled --image /run/images \
  --exclude_frames /run/new_admission/exclude_frames.txt \
  --output /run/new_mesh.ply --depth_min 0.1 --depth_max 20
```

准入 CLI 的各阈值与上面的配置同名，例如 `--min_anchors 50 --max_p90_rel 0.10`；
输出必须使用空目录或新目录。`correction/layering_frames.txt` 是准入的输入，
新的 `admission/exclude_frames.txt` 才是启用准入后的融合／修复名单，不能混用。

181已完成同输入、同TSDF参数的粗mesh对照：原peer名单融合168帧／排除7帧；
历史16格准入融合134帧／排除41帧，12格版为137／38，最终采用的8格版为140／35。
仅覆盖门槛变化，原26帧拒绝名单及其他准入条件保持不变。用户预览8格版反馈未见原先分层，
据此选择 `min_grid_coverage: 0.125` 为默认；该反馈不是GT或未采样区域的质量保证。
8格默认调整后全套717项测试通过；本轮粗mesh对照未执行新增排除帧的LingBot修复。产物及限制见
[181准入验证记录](docs/depth_fusion_admission_2026-10-20.md)。

单独运行 TSDF 时，`--exclude_frames /path/to/admission/exclude_frames.txt` 与兼容写法 `--exclude_frame`
均按 COLMAP 图片名解析排除列表，不将帧名中的数字当作 image ID。终端会打印解析条数及实际融合／排除数；
输出 mesh 旁的 `.fusion.json` 保留 `excluded_frames`、`integrated_frames`，以及 `cli_invocation` 中的
原始参数和绝对输入路径。应核对这些记录，避免把此前未排除帧生成的 mesh 当作新结果。
低分辨率 depth 的锚点采样使用 COLMAP 像素中心约定，与对应高分辨率最近邻网格保持一致；
尺度校正和错层检测仍不能保证识别全部错误帧，评分支持不足的未标记帧也可能保留残余分层。

此前未加入融合准入的真实 KiriEngine 普通图片抽样验证覆盖67张输入、58张注册图片，包含4帧自然检出的错层帧，
已完整运行 TSDF、回投和真实 LingBot。整体稀疏锚点一致性改善，但存在未标记帧的残余误差及
部分修复帧的尾部退化。配置、指标和证据路径见[验证记录](docs/pinhole_depth_postprocess_2026-10-20.md)。

### 手动生成最终 BA 相机下的全局 depth

已有 FFBA 输出时，直接使用最终 `refined_gluemap_aba/` 和对应 `images/`：

```bash
python run_depth.py global \
  --ffba_output /path/to/ffba_run \
  --output /path/to/new_global_depth_run
```

也可显式指定 `--refined /path/to/final_colmap --image /path/to/working_rgb`。
算法参数使用 `configs/depth.yaml` 中的 `global_depth`，通过 `--config` 提供局部 YAML 覆盖；
`runtime.device` 控制设备。默认 Pi3X 使用已有本地 Hugging Face 缓存，或通过
`global_depth.checkpoint` 指定本地权重；此入口不会自动下载 Pi3X。

流程为共视区域分块 → 输入固定 BA pose/K 的 Pi3X 前馈 → 块尺度统一 → 逐帧稀疏锚点校正 →
诊断与明显大范围偏移检查 → 可选 TSDF 评估 → 导出校正后的整图 depth。
默认块预算64视图、context 参数16、推理长边504。输入 BA pose/K、RGB 和稀疏点保持不变。
无证据、低覆盖、少量边缘不一致或较差P90记录为 warning，保留该帧和全部有限正 depth。
仅没有任何有限正depth的空图或证据充分的大范围偏移才排除，两类合计默认最多占5%的注册帧；超预算报错并保留诊断。
像素往返阈值 `pixel_threshold: 2.0` 使用前馈网格像素，由实际 `long_side` 换算。

`global_depth.repair.enabled` 默认 `false`，不校验或加载 LingBot 依赖与权重。
手动开启时复用 `depth_postprocess.lingbot.*`，修复结果仍按大范围偏移规则检查。
尺度校正参数复用 `depth_postprocess`，正常前馈入口要求 `mode: scalar`，`--from_corrected` 不再校正也不受该模式约束；
全局流程的深度范围和融合参数使用 `global_depth.tsdf.*`。

主交付是精校正的 Pi3X 整图 depth，或可选修复后的候选 depth。
主输出位于 `<output>/global_depth/`：`depth_npy/` 是 float32 camera-Z，`valid_mask/` 中255为有效、0为无效；
另有兼容的 `depth_u16/` 和预览 `depth_vis/`。读取时应同时核对最终保留／排除名单和 mask。
仅非有限／非正 depth 置0，主 NPY 不按诊断或TSDF深度范围截断。
`global_depth.tsdf.enabled` 默认 `true`，mesh用于观察分层和形状，不回投替换主 depth；可设为 `false`。
TSDF 默认 voxel=0.02、trunc=0.06、depth 范围0.05–20，全部采用 BA 场景单位；Open3D仅在TSDF或repair开启时需要。

已有精校正 NPY 可在新目录中直接复用，跳过 Pi3X 推理、块标定与再次尺度校正，也不需要 Pi3X 权重：

```bash
python run_depth.py global \
  --ffba_output /workspace/tmp/ffba/245_img_data_lite \
  --from_corrected /workspace/tmp/ffba/245_img_data_lite_global_depth/stages/correct/depth_scaled \
  --output /workspace/tmp/ffba/245_img_data_lite_global_depth_relaxed
```

源目录按只读输入处理，重新生成诊断、可选mesh和三格式输出；原失败目录及其标记保持不变。
mesh 是否分层、形状是否完整仍需实际检查。完整配置、分阶段命令和输出约定见
[全局 depth 手动流程](docs/global_depth.md)。

### 独立 MoGe-3 depth 与 TSDF 实验

已有最终 COLMAP 稀疏模型时，可用 `scripts/moge_depth_tsdf.py` 单独运行
MoGe-3 单目 depth → 逐帧尺度对齐 → 可信帧 TSDF。输入为最终 pose/K 和对应工作 RGB，
难以对齐或缺少可信共享几何支持的帧会跳过；不接入 `run.py`，不运行 LingBot。
用法、固定模型依赖、529工作图选择及输出名单见
[独立实验说明](docs/moge3_depth_tsdf.md)。

### 双鱼眼输入

`run_dualfisheye.py` 默认读取 `configs/dualfisheye.yaml`，按全景方案处理同步的 `camera1/`、`camera2/` 图片。该入口固定使用 Pi3X、SIFT + LoMa、有序输入和投影视图内参，负责十视图准备、rig BAE 和下游导出。
标定实验可以用 `scripts/prepare_dualfisheye.py` 指定候选标定 JSON，复用原有源 mask 重新投影。

| 输入 | 配置 | `--dataset` | 源鱼眼内参 |
| --- | --- | --- | --- |
| 同步双鱼眼图片 | `configs/dualfisheye.yaml`，`dualfisheye.input_type: images` | 包含 `camera1/`、`camera2/` 的目录 | 每镜头全序列共享的粗估内参 |
| 原始 INSV 视频 | `configs/dualfisheye_insv.yaml`，`dualfisheye.input_type: insv` | 原始 `.insv` 文件 | 自动读取文件内镜头标定并转换到解码图像坐标 |
| 图片 + 原始 INSV | `configs/dualfisheye_images_insv.yaml` | `camera1/`、`camera2/` 目录；配置中填写 `insv_calibration_path` | 只读取视频标定，按已有图片尺寸转换，不重新抽帧 |

```bash
source /opt/conda/bin/activate

python run_dualfisheye.py \
  --dataset /kiri/fish_data/dualfish \
  --output_dir /kiri/tmp/ffba_dualfish/images_run

python run_dualfisheye.py --config configs/dualfisheye_insv.yaml \
  --dataset /kiri/insv_data/VID_20260913_175229_00_006.insv \
  --output_dir /kiri/tmp/ffba_dualfish/insv_run
```

图片模式按两目录中的相对文件名配对，要求每对代表同一采集时刻；缺配和重复身份会报错。
该入口默认使用粗估标定：圆心为图像中心、半径为短边的一半乘 25/24、名义 FOV 200°。
这些是投影初值，200° 是工程假设，不是测量结果或通用标准。

已有帧同时有原始 INSV 时，可在图片模式配置以下字段，保留现有帧而只读取视频的镜头标定：

```yaml
dualfisheye:
  input_type: images
  insv_calibration_path: /path/to/original.insv
  insv_mapping_json: ""  # 仅改变镜头绑定、裁剪或旋转时需要显式映射
```

默认约定 `camera1/`、`camera2/` 对应原始视频流 0、1，图片为原始整幅解码图，
保持原始方向，可以做等比例 resize。程序结合元数据的流—镜头绑定和实际图片尺寸转换
焦距、主点及畸变模型的像素映射；两路标定仍分别在各自整个序列内共享。
对于 `_00_` / `_10_` 双文件视频，目录分别对应 `_00_` / `_10_`，与指定哪份文件读取标定无关；
已有双路图片时，只读标定不要求伴随视频存在。无法识别布局时需要显式映射。
同一路图片必须尺寸一致，不能把缩放后的图片直接配上原尺寸像素内参。

若曾交换镜头目录、裁剪或旋转，必须提供映射 JSON：`pixel_convention: continuous_corners`，
`cameras.camera1/camera2` 分别指定 `lens_index`、`rotation_degrees` 和需要的 `crop`。
仅凭分辨率无法识别裁剪或旋转；导出工具做过这些处理时应核对后显式描述。
不支持的元数据、未知像素域或无效映射会报错，不会静默回退粗标定。

```bash
# 先修改 configs/dualfisheye_images_insv.yaml 中的 insv_calibration_path
python run_dualfisheye.py --config configs/dualfisheye_images_insv.yaml \
  --dataset /path/to/dualfish \
  --output_dir /path/to/output/images_with_insv
```

INSV 模式需要 `ffmpeg`、`ffprobe` 在 PATH 中。双路视频可以放在一个文件中，也可以是老机型的
`_00_` / `_10_` 配对文件：默认寻找同目录中的另一份，或配置 `dualfisheye.insv_companion_path`。
压缩包需要先解包；程序不会自动解压。缺少另一镜头会明确报错。
元数据中的 `stream_type=3/4` 与规范文件布局决定镜头绑定；非规范文件名可通过
`dualfisheye.insv_mapping_json` 显式指定绑定。按原始视频像素解码，不自动旋转，
标定转换使用实际视频尺寸与元数据裁切域，不沿用此前导出图片的 180° 半转映射。

视频抽取数量在配置中修改：

```yaml
dualfisheye:
  input_type: insv
  max_frame_pairs: 200
  insv_companion_path: ""  # 配对文件位于其他位置时填写
```

默认 `sampling_fps: 0` 时，`max_frame_pairs` 至少为 3；实际抽取 `min(两路共有同步帧数, max_frame_pairs)` 对，
均匀覆盖两路共同完整时段并包含共有首末帧，两镜头使用同一组帧索引。
若要每秒抽一对、覆盖全部时长且不限制帧数，使用：

```yaml
dualfisheye:
  input_type: insv
  sampling_fps: 1.0
  max_frame_pairs: -1
```

按从首帧开始的等间隔时间点选择最近同步原始帧；保留原生鱼眼尺寸，不 resize 或自动旋转。
正数 `max_frame_pairs` 在定频模式中是上限检查，超过会报错，不会静默降低抽帧频率。
末尾帧数不等时使用共有前缀，并记录多出的尾帧；起始时间偏移或共有帧 PTS 不同步会报错。
`num_images`、`subsample` 仅用于图片模式；INSV 模式需保持 `input.num_images: -1`、`input.subsample: 1`。
不支持的元数据模型或无法核对的镜头绑定会报错。

两种入口后续流程相同：每个时刻生成前后各 `center/left/right/up/down`，中心及四个 ±45° 朝向，
共十张统一尺寸的正方形 pinhole；水平和垂直 FOV 默认均为 110°，可用 `pinhole_fov` 调整。
Pi3X 将对应图片整张缩至 280×280，使用同步缩放的已知 K；SIFT、BAE 与下游图片使用配置指定的
正式分辨率，当前默认固定为 1024×1024。LoMa 仍有自己的 detector/descriptor 输入缩放，工作图片变大不保证各阶段同比增加细节。
前后主干按时序分别分块重建，少量桥接批次统一坐标系，辅助预测不进入最终模型。

投影尺寸默认固定为 1024，可显式设置 `pinhole_size: 0`，由真实 INSV 标定或共享粗源模型自动确定。
旧配置 `dualfisheye.work_size` 已移除：

```yaml
dualfisheye:
  source_max_side: 0     # 可选源采样预算；0 使用原生分辨率，不放大较小源图
  pinhole_size: 1024     # 当前默认；0 显式启用自动尺寸，正整数指定十张图的精确统一边长
  pinhole_max_size: 2048 # 输出上限；0 不限制。手动尺寸超过正数上限会报错
  pinhole_fov: 110.0     # 每张正方形透视图的 HFOV/VFOV，必须在 (0,180) 度
```

`source_fov` 继续描述无标定时的粗鱼眼源模型；`pinhole_fov` 描述输出透视图的视场。

自动规则以每个物理镜头光轴中心一比一采样为基准：粗等距模型的角采样为 `f`，Mei 为
`f/(1+xi)`；取两镜头、两轴经源预算缩放后的最大值 `a`，计算 `S=2*a*tan(FOV/2)`，
向上对齐到 16 像素后应用输出上限。它是明确的采样预算，不保证五视图全域一比一，也不替代标定。
源图保持原生像素和长宽比，`source_max_side` 只改变目标采样密度，不会先写一份缩小/拉伸的鱼眼图；
例如 2944×2880 源图使用 1920 预算，对应约 1920×1878 的虚拟预算，重映射仍直接读取原图。

1920²粗源模型（200°、半径系数25/24）在 110° 自动为1648²，在90°为1152²；05真实标定
原生自动候选约2672²，启用自动尺寸后，默认输出上限使其为2048²，源预算1920时约1744²。具体候选、上限是否生效、
实际 K 与像素缩放记录在 `prepared/prepared_manifest.json` 的 `projection_resolution`、
`resolved_config.yaml` 的 `run.projection_resolution` 和 `summary.json`。

需要保持旧工作尺寸时，将旧 `work_size: 1024` 改为 `pinhole_size: 1024`，保持 `pinhole_fov: 110`。
尺寸、源预算、FOV 或源标定改变均需新的输出目录；旧 prepared/匹配/初始化缓存不会混用。
调整 FOV 也会改变实际覆盖与可匹配方向，匹配视锥门限随真实 K 更新。

双鱼眼的像素容忍度以旧1024/110°为基准，按 `s=实际焦距/旧焦距` 缩放：SIFT/LoMa几何验证（含
COLMAP 的水印检测和未启用的静止匹配像素容差；开关与边缘比例不变）、
三角化合并/补全、PnP工作图接受误差、最终4px过滤、BAE Huber和人物10px膨胀。配置的pixel类型
过滤阈值同样按基准解释；angular/normalized阈值、Pi3X的280坐标、源图像素域阈值和模型内部阈值不缩放。
因此改变FOV时使用焦距比而非简单边长比；有效阈值写入各阶段报告。普通pinhole参数语义保持原样。

自动采样尺寸不保证重建质量单调提升：本次05/200对真实标定对照中，2048的固定原图匹配P90角误差
为0.596°，旧1024为0.331°，退化集中在已有弱段。该数据可设置 `pinhole_size: 1024` 保留旧采样。
方法、耗时和限制见[自动尺寸评估](docs/adaptive_projection_evaluation.md)。

采集类型默认是 `dualfisheye.profile: panorama`，使用上述前后两路主干与桥接。
对于上下镜头且一路主要朝天的无人机全景，配置：

```yaml
dualfisheye:
  profile: drone
  ground_camera: camera1  # 按本次数据实际朝向填写 camera1 或 camera2
  initial_rig_path: ""   # 可选：已有可信外参时填写
```

当前没有经验证可可靠判断下镜头的方向元数据，因此无人机模式必须显式选择；
不能把某个视频流序号永久等同于下镜头。`ground_camera` 只选择进入 Pi3X 的 center 序列，
不会交换两路图片、标定或最终相机编号。rig 始终以 `camera1` 为参考，
选择 `camera2` 时会将预测轨迹换算回这个统一参考系。

无人机模式跳过独立的上镜头 Pi3X 与桥接。缺少人工外参时，先从少量均匀时刻的侧向透视图，
利用有效 mask 和 CPU SIFT 匹配稳健估计一份共享相对旋转；要求多个时刻及足够角分布的支持，
证据不足时停止并提示提供外参。初始平移设零是光心重合近似，不是物理基线测量。
后续 SIFT/LoMa、rig BAE 与下游训练仍使用两路十视图；
`optimize_extrinsics: true` 时继续优化全序列共享的 SE(3)。

可选 JSON 必须包含有限、刚性的 4×4 `back_from_rig` 和非空 `evidence`，
其约定为 `X_camera2 = back_from_rig @ X_camera1`。
相对旋转应来自标定或可信匹配；平移使用重建场景单位，不能把厘米单位的物理基线
直接填入任意尺度的重建。初始化缓存绑定所选镜头、投影和外参来源，切换配置不会复用旧轨迹。

```bash
# 先核对 configs/dualfisheye_drone.yaml 的 ground_camera
python run_dualfisheye.py --config configs/dualfisheye_drone.yaml \
  --dataset /path/to/drone.insv \
  --output_dir /path/to/output/drone
```

无人机使用已有图片时，把同一配置的 `input_type` 改成 `images`，`--dataset` 指向双鱼眼目录；
有原始视频再填写 `insv_calibration_path`，没有则使用粗估标定。

圆外和投影无效区始终排除；双鱼眼示例配置同时启用可选人物 mask。人物检测使用 YOLO 与
`ZhengPeng7/BiRefNet-portrait`，覆盖检测到的全部人物，并通过源鱼眼像素保持各视图 mask 一致。
中心/侧向的 SIFT 上限为 4096/2048，LoMa 为 1024/512，可在配置中调整。
新增依赖见 [requirements-dualfisheye.txt](requirements-dualfisheye.txt)；需先配置好 Pi3X、LoMa 和 BAE 的 CUDA 环境。

最终模型使用一个 Rig、十个虚拟 camera/sensor，每个时刻一个 Frame。
BAE 优化每时刻 rig pose、三维点和全序列共享的后镜头 SE(3)；同镜头五视图共光心、相对旋转固定。
投影后的工作 K 固定，`bae.optimize_intrinsics: false`；源鱼眼内参也不在此 BAE 中优化。
INSV 记录的物理基线和旋转未直接用于重建定尺度，输出仍为任意场景单位。

双鱼眼在全部 BAE 外层迭代、最终重投影过滤和物理镜头观测去重结束后，进行一次最终点过滤：

```yaml
dualfisheye:
  final_min_tri_angle: 1.0       # 度，[0,90]；0 关闭最终三角化角检查
  max_point_distance_ratio: 10.0 # 非负有限数；0 关闭距离裁切
```

先检查保留观测的最大有效三角化角，采用 COLMAP 的锐角定义 `min(θ, 180°−θ)`，
小于 1° 的点整点删除。建点时的 `refinement.tri_min_angle`
不能代替这一步：BA 会移动光心和点，后续删观测也可能移除原本提供足够视差的观测。
然后使用最终所有已注册的物理 `(frame, lens)` 光心 `C`，每个只计一次，计算
`D = 2 * P90(||C - median(C)||)`，其中 median 是各坐标分量的中位数。
距最近物理光心大于 `max_point_distance_ratio * D` 的点整点删除；D 只计算一次，
不随删点变化。这个尺度随场景平移和正比例缩放保持对应关系，不是米，也不是异常点真值。
真实远景可能超过 10D，开放场景可关闭距离裁切。轨迹尺度退化时跳过距离裁切并记录原因，
最终三角化角检查仍正常执行。

两项设置均只清理最终输出，不反馈到 BA 循环，也不重跑 BA；保留点的坐标、相机 pose 和 rig
外参不变，不保证能改善后续高斯训练质量。人物 mask 保持原有行为。
`reconstruction/final_point_filter.json` 记录两阶段删除的点数、观测数、D、距离上限、
跳过原因和前后统计，`refinement_report.json` 的 `final_point_filter` 字段及
`summary.json` 的 `refinement` 中也保留这些结果。最终 sparse、PLY 与 downstream 使用同一过滤结果。
更改这些参数需使用新的输出目录，不能在旧 refinement 缓存上静默变更；设为 0 可独立关闭对应步骤，
两项均设为 0 可作为旧行为对照。

03 数据验证固定使用已有的 1024/110° 工作图、初始化、匹配及人物/天空 mask，重放三轮
20 次 rig BAE，并保存同一次 BA 在最终点过滤前后的模型。机器中断后复用完整的首轮三角化
快照，其余两轮继续重新三角化；这不是重新分割、提特征的全流程 fresh 运行。
本次过滤前为 365,630 点 / 1,784,843 观测，1° 复检删除 5,995 点 / 16,775 观测，
10D 再删除 15 点 / 34 观测，最终为 359,620 点 / 1,768,034 观测。
另在历史固定最终模型上验证了 364,434→358,619 点，与此前只读审计的 5,802+13 点删除一致。
两组均比较同一模型过滤前后；不以不同 BA 重放之间的变化评价过滤效果。
独立核验确认两组相机/rig/内参、保留点 XYZ/track 及全部 2D 坐标精确不变，原有
4,912,836 条固定 SIFT 对应的角误差也逐条相同。新重放的 <1° 点由 5,995 变为 0，
>10D 点由 34 变为 0；观测减少 0.942%，没有新增零锚点或少于 10 锚点的视图，
单视图锚点损失最多 8.10%，8×8 覆盖网格最多少 2 格。主 sparse、PLY 和携带人物/天空 mask
的 2000 张下游图片一致性验证通过。旧历史模型与新 BA 重放的固定匹配 P90 分别为
0.55774° / 0.58216°，各自过滤前后均不变；这两个不同优化结果之间的差异不是过滤的配对对照。
本次未重跑 MoGe 深度对齐或高斯渲染；稀疏锚点数检查不保证深度拟合通过，固定已有匹配也不是
独立留出或物理真值。完整输入冻结、恢复边界、日志和配对评价在
`/kiri/tmp/ffba_dualfish/final_filter03_1020/`。

另在 03 上完成五组 BA loop 对照，保持 1024、人物/天空 mask、初始化和匹配不变，10D 仅用于最终输出。
仅加每轮前置 1° 未见改善；每轮清理后额外短 BA5 的整套方案，固定原始鱼眼对应的极线角中位数
由 0.031375° 降至 0.029484°，P90 由 0.233122° 降至 0.195092°，但 P95/RMSE 略差，收益存在局部集中。
末轮同预算的清理前后短 BA 对照，其改善方向在一次局部复测中复现。逐轮方案还增加 15 步 BA，
并观察到同输入求解的数值差异；这些是几何一致性证据，不是绝对位姿或高斯渲染质量证明。
生产 BA loop 默认保持不变。设计、完整指标、复测与输出路径见
[03 BA 过滤对照报告](docs/ba_filter_ab03_2026-10-20.md)。

随后在同一第三轮三角化／去重／SelectTrack 快照上，比较最后 BA20 前是否加入
观测角1°、像素4px、去重及三角化角1°清理，两种策略各作两次局部重复，仍固定1024、mask和匹配，10D仅在最终输出。
两次前清理的固定鱼眼主对应 P90 均约0.2810°，高于两次新对照的0.2321°／0.2645°，
≤0.5°的对应分别少94／54条，最终观测减少约14%。总体中位数受同输入求解波动影响，辅助测试有改善项；
本次不支持把这套联合前清理作为质量改进，生产顺序保持不变。该实验复用共同前两轮及第三轮选轨迹结果，
不代表完整流程重复或绝对位姿／渲染质量验证，详见
[03 最后一轮 BA 前清理报告](docs/last_ba_preclean03_2026-10-20.md)。

观测较多时可设置公共参数 `bae.matrix_free_normal: true`，普通 pinhole 和双鱼眼 BAE 均支持。
它通过 `Jᵀ(Jv)` 求解，
避免显式构建完整 `JᵀJ` 的显存峰值。它保留全部观测、FP64、原有残差与 rig 约束，
继续使用相同容差的 PCG；每次迭代需要更多稀疏乘法，实际耗时可能增加。
默认关闭，无人机示例配置显式开启。旧配置中的 `dualfisheye.bae_matrix_free_normal` 请迁移至：

```yaml
bae:
  matrix_free_normal: true
```

结果位于 `reconstruction/downstream/`：`images/`、`masks/` 包含与最终 pose 对应的全部十视图，
`sparse/0/` 保存 COLMAP 相机、pose、rig/frame 与三维点；`manifest.json` 记录逐图身份、K 和
`cam_from_world`，`validation.json` 校验图片、mask、尺寸、pose 与 checksum。默认复制实体文件，可整目录搬运。

#### 接入现有 MoGe / FastGS

使用独立转换脚本，将最终 `reconstruction/downstream/` 转为
`CloudInstaProcess/training/run_fisheye.py` 的 SfM 阶段之后所需的目录。
不修改旧管道；转换后直接调用其现有 depth 和 FastGS 入口，跳过拆视频、mask 和 SfM 阶段。

转换会将十视图平铺并命名为 `images/frame_000000_cam1_center.jpg` 等，mask 改为
`masks/frame_000000_cam1_center.png`，并同步更新 `sparse/0` 中的 COLMAP 图片名。
这也是 MoGe 按镜头分组及 DiFix 识别双鱼眼视角所要求的命名。
图片和 mask 的内容、实际工作分辨率与 FOV、K、最终 pose、rig/frame、三维点与 tracks 全部保留。
`conversion_manifest.json` 记录转换前后逐图映射；无需生成 `transforms.json` 或重新投影。

```bash
source /opt/conda/bin/activate
cd /kiri/ffba
FFBA_FASTGS_SFM=/kiri/tmp/ffba_dualfish/insv_fastgs_sfm
FFBA_FASTGS_OUT=/kiri/tmp/ffba_dualfish/insv_fastgs

python scripts/convert_dualfisheye_for_fastgs.py \
  --input_dir /kiri/tmp/ffba_dualfish/insv_run/reconstruction/downstream \
  --output_dir "$FFBA_FASTGS_SFM"

python /kiri/CloudInstaProcess/training/thirdparty/depth-predictor/depth_fisheye_moge_pipeline.py \
  --base_dir "$FFBA_FASTGS_SFM" \
  --masks_dir masks \
  --moge_root /kiri/CloudInstaProcess/training/thirdparty/MoGe \
  --pretrained /data/models/Ruicheng/moge-2-vitl-normal \
  --device cuda

python /kiri/CloudInstaProcess/training/thirdparty/FastGS-Pano/run_pipeline.py \
  -s "$FFBA_FASTGS_SFM" \
  --output_root "$FFBA_FASTGS_OUT" \
  --masks masks \
  --depths moge_fisheye_aligned/aligned_depth_npy \
  --depth_l1_weight_init 1.0 \
  --depth_l1_weight_final 0.01 \
  --frame_gpu_budget 120 \
  --difix_repo /kiri/CloudInstaProcess/training/thirdparty/Difix3D \
  --difix_model /data/models/nvidia/difix_ref
```

转换默认复制文件，要求输出目录不存在；同一文件系统可用 `--file_mode hardlink` 节省存储，
此时源文件与转换文件共享内容，应避免原地修改媒体文件。
源 `downstream` 会先校验，FastGS 所要求的居中主点也会检查。
MoGe 使用转换后的稀疏点和 tracks 将深度对齐到本次重建的场景尺度，不能沿用另一套 SfM 的已对齐深度。
FastGS 会按需从 `points3D.bin` 生成自己的 `points3D.ply`。

两个重建入口均支持 `person.enabled` 和 `sky.enabled`。普通图片默认都关闭。双鱼眼默认开启人物分割，天空分割由采集预设决定。
修改所用 YAML 即可控制：

```yaml
person:
  enabled: true
  detector: yolov8n.pt
sky:
  enabled: true
  model_dir: /data/models/depth-anything/DA3NESTED-GIANT-LARGE-1.1
  source_dir: ""      # 默认使用已安装的 depth-anything-3；也可指定独立 DA3 src 目录
  process_res: 960
  threshold: 0.5
```

人物分割依赖见 [requirements-dualfisheye.txt](requirements-dualfisheye.txt)，普通图片开启时也需要这些依赖；
关闭人物分割时不会导入 YOLO、Transformers 或加载人物模型。

推理实现位于 `ffba/sky.py`，使用 DA3 Nested 模型的 metric sky head，与原 CloudInstaProcess
采用同一模型、预处理及阈值规则；不再导入 CloudInstaProcess 的脚本。
在已有 GPU 环境中安装可选 SDK（固定上游版本，不自动替换已有 torch / pycolmap）：

```bash
source /opt/conda/bin/activate
python -m pip install --no-deps -r requirements-sky.txt

python run_dualfisheye.py --config configs/dualfisheye_insv_sky.yaml \
  --dataset /path/to/original.insv \
  --output_dir /path/to/output/insv_with_sky
```

本地 `model_dir` 需包含 `config.json` 和 `model.safetensors`；开启时在重建前检查 SDK、权重和
CUDA，关闭时不要求安装 DA3 或提供其权重。其他双鱼眼、无人机及普通 pinhole 配置同样可添加
`sky.enabled: true`，重建命令不变。

双鱼眼在初始化后、SIFT/LoMa 前，使用源标定及初始共享镜头旋转拼接临时 ERP，执行天空检测；
需要时按天空方向旋转 ERP 再做第二次检测，最后恢复原坐标并映射回源鱼眼与十张透视图。
每个时刻仅检测一张全景，不逐张重复检测十视图。
输出为 `sky/source_skymasks/`、`sky/skymasks/`，随最终模型复制到
`reconstruction/downstream/skymasks/`，上述 FastGS 转换脚本会自动携带并改名。
普通 pinhole 在工作图片完成 resize/crop 后、匹配前检测，天空输出为 `skymasks/`，
人物语义输出为 `person_masks/`。过滤低观测图片后沿用原文件名和已生成的 mask，不重复分割。
缓存绑定输入身份、投影、模型和检测配置；完整命中时不加载模型。双鱼眼统计与预览见
`sky/sky_report.json` 和 `sky/sky_preview.jpg`；普通图片统计见 `skymasks/sky_manifest.json`。
源投影或天空配置变化时应使用新的输出目录，避免混用已有缓存或下游数据。

统一的 `feature_masks/` 白色表示允许匹配，黑色表示排除；它合并投影有效区、可选人物和可选天空。
SIFT 使用 COLMAP mask 并校验选点；LoMa 在 top-K 前限制有效区并过滤细化坐标；VGGSfM
在有效区采 ALIKED query，并在映射回工作图后检查中心与邻帧的每个观测。CNN 仍可能处理整张图片，
mask 面积与加速比例不成正比。Pi3X 初始化和无人机初始外参估计先于天空分割。

有效区全空时跳过特征提取；某一后端零特征时只跳过该后端相关匹配，其他后端仍可补充观测。
普通图片最终按合并后的观测数筛选；双鱼眼某张投影视图零特征仍保留该时刻的完整十视图、rig slot
和派生 pose。`prepared/masks/` 与导出的 `masks/` 继续表示投影/人物有效区，天空仅合并到
匹配用 `feature_masks/`，不改变下游 RGB 训练 mask；`skymasks/` 保持白色表示天空。

mask 缓存及双鱼眼 SIFT、LoMa、检索和优化缓存绑定有效 mask 内容与配置；关闭/开启分割、换模型、
修改图片或 mask 后会明确拒绝不兼容缓存，需换输出目录。完整缓存命中不加载分割模型。
旧配置的 `dualfisheye.detector` 迁移到 `person.detector`。单独关闭某类分割时不会加载其模型。

已有转换后数据仍可用独立脚本补天空 mask，调用同一套 FFBA 原生实现：

```bash
python scripts/generate_dualfisheye_sky_masks.py \
  --prepared_dir /path/to/ffba_run/prepared \
  --sfm_dir "$FFBA_FASTGS_SFM" \
  --output_dir /path/to/sky_output
```

`--max_captures 5` 可先均匀抽样检查；继续全量运行时复用已完成时刻。

MoGe 自动读取转换目录中的 `skymasks/`；白色表示天空，不能用白色有效的特征 mask 代替。
它仅为“天空且 MoGe 原始预测无效”的像素设置天空深度，不排除天空的 RGB 训练。
`sky.enabled: false` 时保留原有无天空 mask 的行为。上下镜头（如 A1）应给 MoGe 追加
`--disable_inverted_filter`，避免把绕竖直光轴的正常转向当成倒置。
转换保留 FFBA 世界坐标和任意尺度，不添加 gyro 重力摆正。
现有默认 MoGe / FastGS / DiFix 不要求重力摆正；若另行启用 DiFix 的 coverage 采样，需先核对其固定世界上方向假设。

历史测试支持 INSV 标定改善投影和重建一致性；继续微调源焦距未显示稳定收益。
GeoCalib 的 center 固定焦距试验有少量精度收益和覆盖损失，五视图源标定在两批数据上均退化；
其试验代码已移除。数值、限制与历史产物索引见 [双鱼眼实验记录](docs/dualfisheye_experiments.md)，
当前几何与输入边界见 [双鱼眼 rig 设计](.ai/plan/dualfisheye_rig_design.md)。

### LoMa prior CLI（云端 789_room）

在已配置的 Ubuntu / RTX 4090 环境中，从当前整理分支运行：

```bash
source /opt/conda/bin/activate && conda activate gluemap-merg3r
cd /kiri/FeedForwardWithBA
set -o pipefail
mkdir -p /kiri/tmp/ffba_789_loma

python -u run.py \
  --config config.yaml \
  --dataset /kiri/codex_use_data/789_room/image \
  --prior_transforms_json /kiri/codex_use_data/789_room/transforms.json \
  --output_dir /kiri/tmp/ffba_789_loma \
  --input_order ordered \
  --prior_provider loma \
  2>&1 | tee /kiri/tmp/ffba_789_loma/run.log
```

其他数据请修改输入、先验和输出路径；每次实验使用独立输出目录。
纯图片也可以显式选择 VGGSfM。

```bash
python -u run.py \
  --dataset /path/to/images \
  --output_dir /path/to/output \
  --input_order ordered \
  --prior_provider vggsfm
```

## 配置

两个重建入口都接受 `--dataset`、`--output_dir` 和 `--config`。普通图片的 `run.py` 另支持 `--prior_transforms_json`、`--input_order`、`--ff_provider` 和 `--prior_provider`。
原来通过 `run.py` 启动的双鱼眼任务改用 `run_dualfisheye.py`，INSV、无人机和天空预设沿用原路径。每份实验 YAML 只需覆盖对应默认文件中的参数。旧配置若显式声明输入格式、rig 的匹配器或固定内参，值须与入口一致。
双鱼眼基准沿用原全景预设的 `person.enabled: true` 和 `bae.huber_delta: 2.0`。曾依赖普通图片默认值的自定义鱼眼实验，可在覆盖文件中显式设置这两项。
迁移旧命令时，`--mode standard` 改为 `--prior_provider vggsfm`，`--mode lite` 改为 `--prior_provider loma`。YAML 的 `pipeline.mode` 同样迁移到 `prior.provider`。
原实验中的 `depth_postprocess`、`global_depth` 段放入单独的 depth YAML，删除 `depth_postprocess.enabled`，在运行 `run_depth.py` 时通过 `--config` 传入。原针孔深度预设使用的 `scalar` 已是默认值。
旧的 `--ba_backend`、`--vggsfm_schedule_mode`、`--loma_match_batch_size` 等参数已移除；请在 YAML 中配置。

普通图片的配置优先级为 `config.yaml` → 实验 YAML → CLI 的 `ff_provider` / `prior_provider` / `input_order`。
双鱼眼的配置优先级为 `configs/dualfisheye.yaml` → 实验 YAML。全景图宽度 `sky.erp_width` 在双鱼眼配置中设置。
未知字段、重复键、错误类型和非法范围会在模型加载前报错。

```yaml
# experiment.yaml
prior:
  provider: vggsfm
  vggsfm:
    group_strategy: sift_pose_dino
    group_batch_size: 3
  loma:
    match_batch_size: 2
bae:
  optimize_intrinsics: true
```

| 分组 | 内容 |
| --- | --- |
| `pipeline.input_order` | ordered / unordered |
| `prior.provider` | vggsfm / loma |
| `input` | 图片采样、low/high 分辨率 |
| `retrieval` | DINO 相似度混合；long_side/batch_size 保留先验 pose 路径的预处理设置，前馈路径仍复用 low images |
| `initialization.feedforward` | 前馈模型、内参估计、子集大小、重叠和现有划分设置 |
| `sift` | pose 邻居、旋转阈值、时序窗口、强边的内点和覆盖判据 |
| `prior.vggsfm` | group 策略、center gap、query、阈值、batch、权重路径 |
| `prior.loma` | 单图特征点上限、DINO top-k、3/5/5、batch、workers、cache |
| `refinement` | 三角化、全来源 SelectTrack、过滤和外层迭代 |
| `bae` | 优化轮数、内参、gauge、Huber 和观测预算 |
| `runtime` | device、图片 workers、日志 |

### VGGSfM group

center 始终采用 SIFT 支持引导的抽稀。默认 `prior.vggsfm.max_center_gap: 3`，相邻 center 的调度位置差最多为 3，中间最多跳过 2 帧；SIFT 支持不足时提前选 center。有序输入按帧序、无序输入按 DINO 内部顺序计数。SIFT 支持充分时约每三帧选一个 center，此参数不影响 LoMa。

group 保留两种选择：

| `prior.vggsfm.group_strategy` | 有深度 | 无深度 |
| --- | --- | --- |
| `projected_overlap`（默认） | 深度投影重叠 | fallback 到 `sift_pose_dino` |
| `sift_pose_dino` | SIFT / pose / DINO | SIFT / pose / DINO |

两种策略都保留 owned frames、有效的相邻 center bridge、候选补充三层 group。
输出记录 requested/effective strategy 与 fallback reason；深度数据错配或计算异常不会被当成“缺少深度”吞掉。

### 共同后端与 LoMa 匹配

唯一 BA 后端是 BAE，只处理真实 tracks；正式流程已去掉 Ceres BA 和 virtual-track 构建。
仍使用 PyCOLMAP/GlueMap 的匹配、几何验证、三角化、SelectTrack 和模型读写。

- 三角化固定 `ignore_two_view_tracks=True`，不保证后续过滤后的所有 track 均有至少 3 个观测。
- SIFT 和 prior 全部参与 SelectTrack，支持阈值默认 512；“共同筛选”不是保留全部 tracks。
- 默认三轮 refinement，每轮 BAE 优化 20 次；仅最终轮执行原有逐级 post-BA filter。
- 普通图片可设置 `refinement.drop_zero_observation_frames: true`（默认 `false`）：每轮三角化、SelectTrack、观测过滤和 BAE 完成后，永久移除零 3D 观测的单图 frame/image，再将剩余模型用于下一轮三角化。仍有至少一个 3D 观测的帧保留；原 image/frame ID、共享相机和保留几何不重编号。共享多图 frame 遇到此删除会报错，避免连带删除 rig 成员；双鱼眼流程不使用此开关。
- 每轮删除名单和注册帧数量写入 `refine_stats.json` 的 `augmented_refinement.iterations[].zero_observation_frame_filter`，同级汇总记录删除发生的轮次。最终 1°/10D 点过滤仍在全部 refinement 之后执行，可能再次产生零观测帧；该开关不在最终点过滤之后额外删帧。没有注册帧剩余时明确报错。
- 默认优化内参，Huber delta 为 1，最终轮为 2；前置 angular filter 为 1°。
- 普通图片使用 LoMa 时，`prior.loma.max_keypoints` 控制每张工作图在检测阶段最多提取的特征点数，默认 2048，取正整数。`prior_loma_stats.json` 中的 `num_keypoints` 记录经过有效区域 mask 筛选后每张图的实际点数。双鱼眼分别使用 `dualfisheye.loma_center_budget` 和 `dualfisheye.loma_side_budget`。
- LoMa 要求 `bae.max_observations` ≤0。VGGSfM 默认也关闭观测预算，可在 YAML 中设置。
- LoMa 内部 PyTorch CPU 线程固定 8，退出 prior 阶段时恢复原值。CPU/CUDA cache 均为进程内缓存，在进入 BAE 前释放。
- LoMa pair 池为 pose ∪ DINO top-30 ∪ temporal（仅有序）；保留 temporal，每图对其余 sufficient/insufficient/untried 候选最多选 3/5/5，任一方向选中即执行。

529 张 SIFT+LoMa 固定初始化／匹配的三组对照中，逐轮删除零观测帧未显示整体质量下降，
也未证明稳定提升；被删除帧之一在重复基线仅恢复2条观测。指标、求解波动和局部变化见
[零观测帧对照记录](docs/zero_observation_frames_529_2026-10-20.md)。开关继续默认关闭。

SelectTrack 日志中的 `scope=all_sources` 表示两类来源共同参与筛选；`SIFT-only`、`prior-only`、
`mixed` 显示真实来源的轨迹数量。旧版底层输出的 `0 SIFT` 指没有直接保护的 SIFT 轨迹，
并不表示 SIFT 特征未合入重建。

使用 angular 误差筛选时，双鱼眼每轮在 SelectTrack 后、BAE 前输出按 SIFT/LoMa 来源分组的角误差均值、中位数、P90 和
低于配置阈值的比例，统计写入 `reconstruction/refinement_report.json` 的
`iterations[].angular_errors_by_track_source`。`stage=after_select_before_ba` 标明统计时点，
阈值使用配置名义值，默认 1°；通过率按有限观测计算，非有限误差单列。`runtime.debug_print: false`
关闭这部分终端输出，报告仍保留统计。诊断参数不参与缓存身份；配置身份匹配的完整缓存仍复用原报告，不会自动回填缺失统计。

## 输出

- `resolved_config.yaml`：本次最终配置、顺序语义、实际 group fallback、代码版本与 dirty 状态；用于审计，包含运行元数据，不作为输入覆盖文件。
- `pipeline_config.json` / `pipeline_stage_a_summary.json` / `pipeline_run_summary.json`：阶段配置、图片名称顺序、计时与输出位置。
- `refine_stats.json`：SIFT/prior 来源、筛选前后数量、覆盖、优化和计时。
- `vggsfm_schedule.json` 或 `prior_loma_pairs.json` / `prior_loma_stats.json`：各自调度、pair 与执行明细。
- `database_sift.db`、prior DB、`database_merged.db`：匹配与合并产物。
- `refined_gluemap_aba/`：最终 COLMAP 模型；有深度时继续导出 `pred_depth/`。

## 代码结构

```text
ffba/
  config.py                 # 普通图片配置和 CLI
  reconstruction_config.py  # 两种重建共有的参数校验、路径处理和审计输出
  pipeline.py               # 普通 pinhole 主流程调度
  dualfisheye/              # 输入/标定 → 透视图及 mask → 初始化 → 匹配 → rig BAE → 导出
  refinement.py             # Stage B：连接匹配与重建
  types.py                  # Stage A 状态
  refinement_config.py      # 后端配置适配（默认值来自同一 YAML）
  initialization/           # 图片、DINO、Pi3X、pose 导入、划分、Sim3 对齐
  matching/                 # SIFT、center 调度、group、VGGSfM、LoMa
  reconstruction/           # 数据库、三角化、SelectTrack、过滤、BAE
  reporting/                # 统计、深度导出、group 可视化
  depth/                    # 独立深度配置、前馈 depth 后处理及全局 Pi3X depth
  sky.py                    # 可选 DA3 天空推理与普通图片缓存
  masks.py                  # 可选人物分割、统一 feature_masks 及内容缓存
```

双鱼眼正式链路由 `ffba/dualfisheye/pipeline.py` 串联：

```text
config.py                   # 双鱼眼配置和 CLI
inputs.py / video.py        # 配对图片、同步抽帧与输入约定
insv.py / calibration_source.py  # 元数据解析、镜头绑定、源像素标定转换
preparation.py / masks.py   # 一次性生成十视图与一致的有效 mask
initialization.py           # panorama 双序列桥接 / drone 单镜头轨迹
rig_bootstrap.py            # drone 无人工外参时的小规模共享旋转估计
matching.py                # 正式透视图上的 SIFT + LoMa
scene.py / bae.py / reconstruction.py  # rig 模型、优化、筛选
export.py / fastgs.py / sky.py  # 下游输出与脚本使用的转换能力
```

已删除无引用的旧 MERG3R 入口、重复 BAE 实现及旧 `algos` 算法。`run.sh` 将参数转发给普通图片入口 `run.py`。Depth 后处理归入 `ffba/depth/`，原相关脚本和
`algos/lingbot_depth_refine.py` 只保留兼容入口；少量 `utils` 转发和实验标定模块仍保留。
`calibration.py`、`source_refinement.py`、`evaluation.py` 供历史实验脚本使用，
不参与上述正式链路。旧 YAML 的 `initialization_strategy: front_only` 改用
`profile: drone` 加 `ground_camera`；`initialization_projection` 试验字段已移除，
Pi3X、匹配和 BAE 统一使用当前源标定生成的透视图。
[旧流程与实验 CLI](docs/legacy_pipeline.md) 仅供历史对照，不能直接用于新入口。
设计和验证记录见 [整理方案](.ai/plan/pipeline_cleanup_design.md)。

## 环境与验证

复用已有 `gluemap-merg3r` GPU 环境。新配置加载需要 `PyYAML`；LoMa 的依赖见
[third_party/LoMa/pyproject.toml](third_party/LoMa/pyproject.toml)，首次加载按上游机制下载权重。
VGGSfM 权重位置在 `prior.vggsfm.weights` 配置；GlueMap、BAE、Pi3X 的安装需求与整理前相同。

```bash
python run.py --help
python run_dualfisheye.py --help
python -m pytest -q tests
```

`--help` 不加载 torch 或模型。完整测试需要 torch、pycolmap 与 pygluemap；CPU 主机可运行配置及匹配数据逻辑测试，不能替代 GPU 端到端验收。

普通图片最终点过滤、可选depth后处理、Pi3X allocator默认值、depth像素采样及8格融合准入默认值的完整测试为 **717 passed**，5条已知依赖警告。
测试覆盖 BA 后观测丢失导致的视差退化、共光心虚拟视图、锐角语义、普通逐图／双鱼眼物理光心尺度、
距离开关与边界、退化轨迹、保留几何和观测索引不变，以及最终统计与导出的流程位置。
depth 测试覆盖尺度校正、真实错层检测、名称与不连续编号映射、像素网格转换、实际 Open3D
平面融合与 camera-Z 回投、LingBot 批处理、依赖延迟加载、完整输出及缓存失效。
allocator 测试通过独立新进程验证实际入口的导入时序、外部设置保留／别名兼容、CPU／prior 旁路及运行元数据。
新增逐轮零观测帧清理后，完整 `python -m pytest -q tests` 为 **736 passed**，5条已知依赖警告。
覆盖0／1观测边界、非连续ID、共享相机、rig安全拒绝、真实PyCOLMAP保存重读和连续三角化不恢复删帧、
BA→删帧→下一轮seed的顺序、关闭时保留恢复机会，以及最终点过滤后不额外删帧。
depth 采样测试另覆盖阶跃深度的低／高网格一致性及边界像素；真实 TSDF CLI 测试覆盖两种排除参数拼写，
乱序非连续 ID 下的名称排除和原始调用记录。
另已用67张真实普通图片完成 GPU 全流程及独立产物验收，详见[验证记录](docs/pinhole_depth_postprocess_2026-10-20.md)。

双鱼眼输入整理阶段通过 **370 项回归测试**（含 CUDA rig BAE），并用真实 03、04 数据验证输入标定；
03 的自动镜头绑定与旧显式 mapping 数值一致。新增无人机 SIFT 初始化在 04 的已有投影图上
重新提取与匹配，CPU 约 38 秒，609 个内点覆盖 8/8 采样时刻，角误差中位数 0.119°、P90 0.260°。
本次未重跑整套 SfM / 高斯训练，也没有新增完整重建质量 A/B。

新增原生天空能力后，**423 项回归测试全部通过**。真实 04 的一对 3840×3840 源图成功生成两张源
天空 mask 与十张 1024×1024 透视天空 mask，两张源 mask 与此前 CloudInstaProcess 适配版同一对结果
逐像素一致；另验证了普通透视图分割和完整缓存复用。该验证未重跑全序列天空分割或 MoGe / FastGS。

统一 `feature_masks` 后 **473 项回归测试全部通过**，覆盖两个开关的四种组合、零有效区/零检测点、缓存失效、工作图坐标转换、
双鱼眼完整十视图与最终观测审计。真实 04 小样本的 SIFT 半图 mask 测试得到 1752/1714/0 个点和
849 个匹配；LoMa 得到 256/256/0 个点、1 个通过几何验证的 pair，保留点全部位于有效区。
另完成实际人物分割与缓存复用、ALIKED 有效区采点、VGGSfM 跟踪调度，以及真实天空 mask 与十视图合成。
这些检查验证了接线和排除区域的约束，未新增全序列重建质量 A/B 或 MoGe / FastGS 训练。

较早的普通 pinhole 整理版曾通过远程 **106 项测试**及 **5 次 8 图 GPU 全流程验证**，覆盖先验/前馈、两种 prior、有序/乱序、深度 fallback 与多子集对齐。详细产物与结论边界见整理方案；尚未完成 789 图质量 A/B。
