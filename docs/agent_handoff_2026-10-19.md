# FFBA 双鱼眼支持：本会话交接

更新日期：2026-10-20（北京时间；文件名保留首次生成日期）。工作目录：`/kiri/ffba`。当前分支：`codex/adaptive-dualfisheye-resolution`，HEAD：`6acedb2`。

本文汇总本会话从双鱼眼方案讨论、实现、实验到自动投影尺寸评估的状态，供下一个 agent 接续。它是交接记录，不是新的实施任务。本文按用户原要求保持未提交、未暂存；本次更新前实现与评估文档已提交，工作树仅本文未追踪。最近新增实现和实测结论见第16节，当前讨论边界见第17节，尚未实施的极远点处理见第18节。不要仅凭旧聊天中的运行状态判断当前后台任务是否仍在运行。

## 1. 先读这些结论

1. 正式双鱼眼链路已经落地：源鱼眼投影为十张 pinhole → Pi3X 初始化 → SIFT + LoMa → rig BAE → 完整十视图与 COLMAP 模型导出。特征、三角化和 BAE 均在透视图工作，不回到鱼眼做正式 BA。
2. 输入支持同步图片、原始 INSV、已有图片 + INSV 标定。普通 pinhole 输入继续保留原设计。无人机用显式 ground_camera 选择朝地镜头，不能把固定视频流编号当作“下镜头”。
3. 当前正式源标定只有两条：没有 INSV 时粗估；有 INSV 时使用其精确源模型并转换像素域。GeoCalib 试验代码已按用户要求删除，只保留历史结论。少量原始鱼眼从零 SfM 自标定未成为正式入口。
4. 人物与天空均为可选开关；普通图片和双鱼眼统一 feature_masks，SIFT / LoMa / VGGSfM 匹配层均已接入。双鱼眼正式 pipeline 仍只支持 lite + SIFT/LoMa，不能把接口支持 VGGSfM 理解成双鱼眼已可切换 VGGSfM。
5. BAE 显存处理有两层：释放阶段间空闲 CUDA 缓存；可选公共 `bae.matrix_free_normal` 避免显式构造 JᵀJ。它们不靠删观测或降精度完成任务。
6. 已检查的 `/kiri/insv_data/03/ffba_run_1019/` 已完成。日志 `0 SIFT` 是底层保护列表标签误导，不是丢失 SIFT；已修正日志并补齐双鱼眼逐轮分来源角误差统计。项目 `tests/` 最近一次 **547 passed，5 条已知上游 warnings，40.47秒**。
7. 一个尚未修复的缓存问题见第 13 节：PyCOLMAP 会触碰 DB mtime，而 refinement 配置在此之前记录 mtime，同输出目录重跑可能误判配置变化。不能把“debug 参数不参与身份”写成“当前所有真实缓存必然能命中”。
8. 公共 `dualfisheye.work_size` 已移除，改为源标定推导十视图统一尺寸，支持源最大边虚拟预算、手动尺寸、输出上限和可配置FOV。默认110°，输出上限2048；源图保留原生数组和长宽比。上限在重映射前决定最终尺寸，没有2672→2048的额外resize。
9. 自动采样有几何依据，但实测未获得稳定质量提升：05/200对真实标定的固定原图匹配P90角误差0.33102°→0.59601°，≤0.5°比例91.066%→89.331%。约81.8%的阈值净损集中在前镜头capture165↔166。连续30对粗标定对照差异较小、区间跨零。不要写成“自动2048无损/更好”；05可手动1024保留旧采样，完整证据见第16节。
10. 极远点处理尚未实施：已有只读审计发现最终低视差track可通过像素过滤，现流程缺少BA及删观测后的最终三角化角复检。仅在内存试过1°过滤，未保存、未重跑BA，未证明会改善pose或高斯。用户要求先记录、暂不修改，详见第18节。

## 2. 用户目标、偏好与范围

- 原始目标是在 FFBA 中支持影石同步双鱼眼，复用 COLMAP/PyCOLMAP 的相机、Rig、Frame、数据库、三角化和读写机制，减小改造范围。
- 最终透视图片必须与 pose 一一对应，能交给 MoGe / FastGS；不能只输出 pose 或 center 图。
- 重构在新分支做；`codex/dualfisheye-cleanup` 来自 `codex/dualfisheye-rig`，当前自动尺寸分支再从cleanup创建。不要在主分支实施。
- 效率目标是消除没有质量收益的冗余计算。降低模型层数、减少特征或粗暴减少匹配对不应当作默认优化。
- `scripts/` 的全面整理用户明确留待后续，本轮没有把所有历史研究脚本都改成正式入口。
- 原有 gyro / 重力数据暂不要求使用；正式输出没有自动重力摆正。
- 人物/天空分割都由配置独立开启；“默认人物 mask”已被后续需求取代，根默认两者均关闭，双鱼眼示例显式启用人物。
- 原始鱼眼尺寸按实际视频读取，不能把用户最初猜测的 4096² 强制用于所有数据；数据 04 实际为 3840²。

环境通常可直接使用：

```bash
source /opt/conda/bin/activate
cd /kiri/ffba
```

本会话实际 Python 为 `/opt/conda/bin/python`，主要 GPU 验证在 RTX 4090 24 GiB。依赖已较完整；不要为排查导入问题盲目替换 torch、pycolmap 或 CUDA。

## 3. 当前文件分工与事实来源

| 入口 / 模块 | 职责 |
| --- | --- |
| `/kiri/ffba/run.py`、`ffba/api.py` | 公开执行入口与输入路由 |
| `config.yaml`、`ffba/config.py` | 完整默认值、严格 schema、CLI 与部分 YAML 合并 |
| `configs/dualfisheye*.yaml` | 双鱼眼各使用场景的局部覆盖，不是独立完整配置 |
| `ffba/pipeline.py`、`ffba/refinement.py` | 原普通 pinhole 主流程与 mask 接线 |
| `ffba/dualfisheye/inputs.py`、`video.py` | 三类源输入、同步抽帧、输入报告 |
| `ffba/dualfisheye/insv.py`、`calibration_source.py`、`geometry.py` | 元数据、流/镜头绑定、源模型与像素映射 |
| `ffba/dualfisheye/preparation.py`、`resolution.py` | 五视图朝向、自动统一采样尺寸、人物/有效区、一致身份 |
| `ffba/dualfisheye/initialization.py`、`alignment.py`、`rig_bootstrap.py` | 时序分块、桥接、共享外参、无人机初始化 |
| `ffba/dualfisheye/matching.py` | capture-aware SIFT、LoMa 候选、mask 和数据库合并 |
| `ffba/masks.py`、`ffba/sky.py`、`ffba/dualfisheye/sky.py` | 共享人物/天空能力、feature_masks 与双鱼眼 ERP 映射 |
| `ffba/dualfisheye/scene.py`、`reconstruction.py`、`bae.py` | PyCOLMAP rig、三角化、去重、SelectTrack、rig BAE |
| `ffba/reconstruction/bae_normal.py` | 普通和 rig BAE 共用的 matrix-free 对角修正 |
| `ffba/reporting/tracks.py`、`ffba/reconstruction/tracks.py` | 真正来源统计、角误差日志与全来源筛选 |
| `ffba/dualfisheye/export.py`、`fastgs.py` | 完整十视图导出、FastGS 格式适配 |
| `scripts/convert_dualfisheye_for_fastgs.py` | 用户调用的独立转换脚本 |
| `README.md` | 当前正式配置、命令和行为说明 |
| `docs/dualfisheye_experiments.md` | 早期实验数字、评价口径、产物索引 |
| `docs/adaptive_projection_evaluation.md` | 自动尺寸实现、完整/粗标定对照、退化定位、耗时与限制 |

`.ai/plan/dualfisheye_rig_design.md` 是较早设计，更新停在 2026-10-14，人物必需、没有天空、输入范围及测试数量等描述已落后。以当前代码、config.yaml、README 和本文为准，不要直接照抄其旧约束。

配置优先级：仓库 config.yaml 默认 → `--config` 部分覆盖 → CLI mode / input_order 覆盖。运行时 dataset、output_dir 等由 CLI 指定；resolved_config.yaml 是审计产物，不是建议复用的输入配置。未知字段、重复键、错误类型/范围会提前拒绝。

当前 presets：

- `configs/dualfisheye.yaml`：纯图片、粗估、panorama。
- `configs/dualfisheye_insv.yaml`：原始 INSV + 均匀最多 200 对。
- `configs/dualfisheye_images_insv.yaml`：已有图片 + 配置的 insv_calibration_path。
- `configs/dualfisheye_drone.yaml`：无人机，必须核对 ground_camera，显式启用公共 matrix-free。
- `configs/dualfisheye_insv_sky.yaml`：原始 INSV + 原生天空能力。

旧字段 `dualfisheye.detector` 已迁移至 `person.detector`；`dualfisheye.bae_matrix_free_normal` 已迁移至 `bae.matrix_free_normal`；公共 `dualfisheye.work_size` 已移除，手动旧尺寸应写 `dualfisheye.pinhole_size: 1024`。不要继续使用旧键。磁盘上的历史resolved/preset可能含旧键，不要直接拿来启动当前代码。

普通 pinhole 的约定继续保留：standard 使用 SIFT-first + VGGSfM，lite 使用 SIFT-guided LoMa-B；默认 ordered，也可显式 unordered。已有 prior_transforms_json 时导入初始 pose/K，不运行 Pi3X、不生成初始深度，VGGSfM projected_overlap 无深度时按规则 fallback。纯图片仍用既有 Pi3X 子集划分与 Sim3 对齐、low/high 图片逻辑。DINO 内部调度不改变数据库身份，不为 unordered 数据伪造时序。正式 BA 后端仅 BAE/真实 tracks，未重新引入 Ceres BA 或 virtual tracks。

## 4. 输入与源标定约定

### 4.1 同步图片

目录必须有 `camera1/`、`camera2/`，按相对文件名配对，一对代表同一时刻。每路整个序列尺寸一致，缺配/重复身份报错。图片模式允许 input.num_images / subsample 选样。

无 INSV 时，每路用一份全序列共享的粗标定：中心为图像中心，圆半径为短边一半乘 25/24，名义源 FOV 200°，等距角度多项式初值。200° 是工程假设，既不是测量值，也不是所有机型通用的标准。

### 4.2 原始 INSV

- 支持单文件双视频流，以及规范 `_00_` / `_10_` 双文件。默认查找伴随文件，也可设置 insv_companion_path；缺少另一路明确失败。
- `sampling_fps: 0` 为默认：按 max_frame_pairs 均匀抽取同步帧对，覆盖共有首末，默认上限 200，至少三对。
- `sampling_fps: 1.0, max_frame_pairs: -1` 为全时长每秒一对、不设上限；正数 max_frame_pairs 此时为上限检查，超限报错，不暗中降采样频率。
- 两路按共同 PTS/同步索引选择；尾部不等用共有前缀并记录；起始偏移或同步失败会拒绝。
- 保留实际解码尺寸，不 resize、不自动旋转。INSV 下 input.num_images=-1、subsample=1。
- 原始 INSV 入口不接受 mapping 中的非零旋转；如需扶正，先生成明确旋转的图片，再走 images + INSV 映射入口（05诊断采用此方法）。
- 需要 ffmpeg / ffprobe。压缩包先解压，正式入口不自动解包。

### 4.3 图片 + INSV

images 入口设置 insv_calibration_path，只读标定、不重新抽帧。默认图片是原始整幅解码、原始方向，可等比例 resize；根据实际图片尺寸转换标定。

镜头交换、裁剪、旋转必须由 insv_mapping_json 显式描述，使用 continuous_corners 约定，逐 camera 指定 lens_index / crop / rotation_degrees。分辨率不能证明图片是否旋转或裁剪。双文件时 camera1/2 按 `_00_` / `_10_` 的稳定布局解释，不能因传入哪份 INSV 就改变绑定。

### 4.4 模型与像素坐标

- 已解析 V3 Mei/Brown 和 V6 Mei/RadtanPro，保留 xi 与完整畸变；不把这些系数强填进 OPENCV_FISHEYE。
- “每物理镜头全序列共享源模型”的设计已采用，但正式 COLMAP 模型是十个 pinhole 虚拟 camera，源鱼眼模型不作为十个 COLMAP camera 的畸变参数。
- 厂商连续角点坐标到数组整数像素中心需处理 crop / scale / 半像素，例如 `cx_array = (cx_vendor - crop_left) * scale_x - 0.5`。COLMAP 与 Pi3X tensor 的半像素约定不同，代码已有换算，修改 resize/K 时必须一起检查。
- INSV 内可提取物理基线候选（历史 OneRS 约 39.948 mm、X6 约 32.321 mm）；没有直接用它对任意尺度 Pi3X/BAE 定尺度。输出仍为场景单位。
- 源参数变化必须从原始鱼眼重新生成 pinhole 和 mask，再重新提特征/匹配，或用严格源像素映射运输观测。不能只修改 K 并沿用旧图像。

## 5. 投影、初始化和 rig 参数化

### 5.1 已收敛的几何边界

每个物理镜头生成 center、left/right/up/down（四向 ±45°），一对鱼眼共十张。十张为统一正方形尺寸，按真实/粗源模型推导，或用pinhole_size手动指定；HFOV=VFOV由pinhole_fov控制、默认110°。旧1024²是历史预算设置，当前默认auto、上限2048。朝向由投影定义，不是十个独立物理镜头。HFOV/VFOV分别配置和横向图片仍未实施或形成正向证据。

同镜头五视图共光心、相对旋转固定；两个物理镜头共享一份全序列 SE(3)；每采集时刻一个 rig pose。形式为：

```text
T_view_from_world(t) = T_view_from_lens · T_lens_from_rig · T_rig_from_world(t)
```

rig 始终以 camera1 为参考，back_from_rig 将 camera1 坐标变到 camera2；不要把外参、光心世界坐标或 camera-to-world 混用。

Pi3X 使用各路 center 的整张 280²低分辨率图片，正式匹配/优化/输出使用实际推导或手动指定的工作尺寸。280图片由已准备的工作图缩小得到，因此工作尺寸变化仍可改变其重采样像素及初始pose。已知投影 pinhole K 同步缩放后作为 Pi3X 条件输入。INSV 源内参通过生成图片与其射线几何间接作用于 Pi3X，不能直接把原始鱼眼 fx/fy/cx/cy 喂作 pinhole K。

### 5.2 panorama

- 默认 sequence_order=temporal；早期 DINO 外观排序曾使时序绕行、分块/跨块 pose 更不稳定。当前双鱼眼不按 DINO 外观排序主干，普通 pinhole 的 DINO 调度不因此取消。
- 前后各自分块 Pi3X，通过共享帧/静态有效像素的 weighted Sim3 对齐。
- 少量 bridge 批次同时包含前后相关图，默认 3 批、每批 8 个时刻，支持 pose conditioning。用于连接前后两路坐标系；辅助预测不进入最终模型。
- 对已对齐同步 poses 稳健估计一份共享相对外参，检查桥接质量。初始化会将它们组织为全局 rig；不要沿用每时刻各自飘动的两路位置。
- 最佳桥接 score 必须不超过0.2；不一致是明确失败条件，不应为让数据“跑通”就放宽阈值。先看方向、mask、同步、共视和前馈输入。
- 前馈对齐依赖有效静态像素，人物/无效 mask 可影响；天空分割晚于这一步，不会拯救 Pi3X 阶段。
- 当前有首轮三角化后的离群 capture PnP 恢复：按过大时序步长寻找候选，用真实 tracks 支持且检查误差改善后恢复。它不是通用“自动 drop 所有跳变相机”功能；用户提过直接丢少量异常 camera，但未作为新默认策略落地。

### 5.3 drone

- 地面 center 序列单独进入 Pi3X，不独立前馈上镜头，不跑前后 bridge。
- 当前没有经验证能自动可靠识别下镜头的元数据，必须显式 ground_camera=camera1/camera2。选择 camera2 后会换算回 camera1 参考系，不交换输入文件或 camera ID。
- 有可信 initial_rig_path 可提供 back_from_rig；必须是有限刚性 4×4，附 evidence，平移为场景单位。
- 缺少外参时，用多个均匀时刻侧向 pinhole 的 CPU SIFT 和有效 mask 稳健估计共享 SO(3)，需要跨时刻、足够角分布的支持。失败就停止，不硬猜旋转。
- 初始平移零是明确的光心重合近似，后续可优化共享 SE(3)。并不证明物理基线为零或一定能恢复真值。
- 最终 SIFT/LoMa、BAE、导出仍使用双镜头十视图。

## 6. 匹配、轨迹身份和效率决策

- 双鱼眼 SIFT 候选按 capture 而非平铺 2000 图序号选择：每时刻 pose 邻居默认 6，加时序 ±2，展开视图后用保守视锥重叠门限过滤，并包含适用的同步跨镜头候选。
- 同时刻、同物理镜头的五视图之间不匹配。它们虽有图像重叠，但共光心，不能提供独立三角化基线。不同时间的这些视图仍可匹配。
- 同时刻前后镜头不是一律没有共视；源 FOV 超过 180° 时边缘有重叠，侧视图可能保留有效候选，按几何筛，不做全局硬排除。
- LoMa 候选为 pose ∪ DINO top-30 ∪ temporal，再按 SIFT 覆盖 sufficient / insufficient / untried 做 3/5/5 补充；保留 temporal，任一方向选中即执行。这不是全图 exhaustive matching。
- 当前 lite 使用 LoMa-B 完整模型，match batch=2、extract batch=4、workers=4/4、CUDA feature cache。batch=4/8 小试吞吐高，但匹配索引/分数不完全等价，未默认切换。轻量模型建议没有形成正式质量等价结论。
- 用户要求已上调 SIFT：center 4096、side 2048；LoMa 保持 1024/512。特征上限不是每张必然达到的数量。
- merged DB 必须保持每图 SIFT prefix + LoMa/prior suffix；来源由 SIFT keypoint count 边界识别。删除/过滤点时同步 descriptors、matches 和 point2D_idx，不能压缩其中一部分后沿用旧索引。
- 每条 track 对同一 `(capture, physical lens)` 至多保留一条观测，避免五个虚拟视图重复加权；按原误差排序选代表，缺少跨时刻支持的点删除。因此十倍图片数不意味着十倍独立约束，也不能仅凭低于 200 万观测判断异常。
- ignore_two_view_tracks=True 用于三角化；后续过滤可让某些剩余 track 长度变短，不能用最终短 track 反推三角化选项失效。
- SelectTrack 为 all_sources：SIFT 与 prior 都可被筛，不对 SIFT 无条件保护；默认支持阈值 512。

等价效率优化已做：重复组才算投影去重误差、调用内缓存不变 pose/K、复用相同几何的最终统计；LoMa 图片预处理避免 float64 中间数组；空人物 mask 不做无用反投影。历史真实快照去重从 48.227→20.443 s、29.057→1.959 s，删除统计和全部 COLMAP binary SHA256 一致。不能把局部倍数当成完整流程倍数。

## 7. 人物、天空和统一 feature_masks

根默认 person.enabled=false、sky.enabled=false；双鱼眼 presets 显式打开人物，天空由 sky preset/用户配置决定。

- 人物：YOLO 检测全部人，再用 ZhengPeng7/BiRefNet-portrait；固定模型 revision，延迟加载。双鱼眼按源像素合并，重新投影以保持十视图一致。关闭时不加载相关模型。
- 天空：FFBA 原生 DA3 Nested metric sky head，与 CloudInstaProcess 的同模型/预处理/阈值对齐，不再导入另一个项目的脚本。依赖 requirements-sky.txt；关闭不需要 SDK/权重。
- 双鱼眼天空使用源标定与初始化相对旋转生成临时 ERP，必要时旋转后补检测再恢复；每个时刻检测 ERP，避免十视图独立重复推理。它忽略很小的两光心分离，不做世界重力对齐。
- 普通图片在正式工作 resize/crop 后分割；双鱼眼人物在 preparation，天空在初始化之后、匹配之前。

必须保持三类 mask 的语义区别：

| 输出 | 白色含义 | 用途 |
| --- | --- | --- |
| feature_masks/ | 允许特征 | 有效投影 AND 非人物 AND 非天空 |
| prepared/masks/、downstream/masks/ | 有效投影且非人物 | 下游 RGB/训练有效区，不自动排除天空 |
| person_masks/、skymasks/ | 人物 / 天空 | 语义 mask；天空另交 MoGe |

普通/双鱼眼都支持统一 feature_masks 参数。COLMAP SIFT 使用 mask 且二次检查；LoMa 在 top-K 前限区、细化后再过滤；VGGSfM 在有效区选 ALIKED query，并逐中心/邻图校验跟踪回传坐标。CNN 仍可能看整图，不保证按 mask 面积等比提速。

全空有效区跳过提特征；某后端零点只跳过该后端相关 pair。普通输入按合并观测筛图；双鱼眼单 view 零点仍保留十个 slot 和派生 pose，不破坏十视图/ID/Frame。全部零点时不会伪造 tracks；不能把有派生 pose 当成该 view 有独立视觉支持。

feature_mask_manifest 绑定图像、源 mask 字节、模型/实现/配置身份及输出 checksum，完整命中不加载模型；中断可续未完成部分。双鱼眼 SIFT、LoMa、检索、优化也绑定有效 mask 身份。切分割开关、换模型、改图或 mask 应用新 output_dir；不能只保留旧特征缓存。mask 命名可能是完整图片名追加 .png（如 .jpg.png），不要和 skymasks 的替换后缀混淆。

统一 mask 接线后有 473 项测试；真实 04 小样本 SIFT 半区/零区为 1752/1714/0 点、849 匹配，LoMa 为 256/256/0 点，保留点均在允许区；同模型天空输出曾逐像素对齐旧项目。没有因此新增完整序列训练质量 A/B，不把接线通过宣传成高斯质量提升。

## 8. BAE：优化项、显存和质量边界

双鱼眼优化每时刻 rig pose、三维点、可选一份全局共享后镜头 SE(3)；同镜头五视图相对旋转和光心固定。当前投影 pinhole K 固定，源鱼眼内参也固定。用户曾提“仅优化光心距离、固定前后旋转”，目前没有新增这种单标量模式；optimize_extrinsics=true 优化整份共享 SE(3)，false 全部固定。普通 pinhole 仍依 bae.optimize_intrinsics 优化内参。

默认三轮外循环，每轮 20 次 BAE，之间重新三角化；外轮不是同一批观测的连续评分。双鱼眼早期 angular filter 用名义阈值的两倍，最终轮名义值，最后还有旧1024/110°基准的4px过滤，实际按焦距比缩放；日志新增的通过率使用配置名义阈值（默认 1°），不是早期放宽的 2°。

### 8.1 空闲 CUDA 缓存交接

120 对数据曾在仅 926,108 观测时 OOM。LoMa 结束 torch reserved 约 12.565 GiB，虽模型/cache 已释放，空闲保留显存仍未归还 driver，cuSPARSE native 工作区无法自动回收它。之前研究分阶段新进程运行，因此同量可跑。

修复在 BAE 阶段边界同步、回收 Python 循环引用、释放空闲 CUDA cache，删除保留模型/data 的统计闭包引用，记录 allocated/reserved/driver free。不释放 live tensors，不裁观测、不改目标函数。非法内存访问后必须退出原进程，不能继续在损坏 CUDA 上下文内重试。

证据：`/kiri/tmp/ffba_dualfish/oom_tmptest120/`；人为保留 13 GiB 空闲 torch cache 的回归中，入口成功归还 driver 并完成 BAE。

### 8.2 matrix-free normal

公共配置 `bae.matrix_free_normal: true` 让普通和双鱼眼都用 Jᵀ(Jv)，避免显式 JᵀJ / cuSPARSE SpGEMM 峰值。默认关闭，无人机 preset 开启。

共享实现补上 clamped_diagonal - raw_diagonal，保持 LM 对角 clamp、固定 gauge 和拒绝步累积 damping 与显式路径一致；只缓存 correction tensor，避免跨轮保留父 operator/Jacobian。

保留全部观测、FP64、Huber、rig 参数化，PCG tol=1e-4、maxiter=250 不放宽。属于同一方程的不同计算形式，有正常浮点迭代差异，不保证逐位相同；稀疏乘法次数增加，耗时可能增加。

有真实 CUDA 普通相机/rig A/B 和 dense/CSR 小方程测试，覆盖焦距优化、固定 gauge、上下 clamp、累积 damping及内存释放。公共参数提升时487项通过，日志修复后497项，自动尺寸及全部像素容差补齐后547项通过。

## 9. 导出与 MoGe / FastGS 接入

`reconstruction/downstream/` 包含：

- images/：与最终 pose 对应的全部十视图。
- masks/：投影/人物有效区；开启天空时另有 skymasks/。
- sparse/0/：COLMAP cameras、images、points3D、rigs、frames。
- manifest.json：逐图身份、K、cam_from_world；validation.json：尺寸、pose、checksum 等检查。

默认复制实体文件，可以整目录搬运。辅助 bridge 相机不导出。

转换脚本只做命名/布局适配：平铺为 frame_000000_cam1_center.jpg 等，mask 改名，并同步 COLMAP image.name。保留图片内容、实际工作尺寸/FOV、K、pose、rig/frame、点与 tracks；自动携带天空 mask，不重新投影、不生成新的 SfM。输出目录必须不存在；hardlink 模式共享内容，不应原地改媒体。

CloudInstaProcess 原流程未为此改造：跳过其解码/mask/SfM，直接调用现有 depth 和 FastGS 入口。MoGe 必须用本次稀疏 tracks 重新对齐深度，不能拿旧 COLMAP 尺度的深度交给新 FFBA；也不能在未对齐坐标系时比较两套 pose。

MoGe 只将“语义天空 AND 原始 MoGe validity 无效”的像素设为 65535，保留模型认为有效的天空普通深度。天空 mask 不是强制所有天空为无穷远，也不是天空 RGB 训练排除 mask。

上下镜头数据要为 MoGe 加 `--disable_inverted_filter`，避免用首张 center image-up 错判无人机正常转向。默认 FastGS / DiFix 无需先重力摆正；如果开启 coverage 采样，需重新核对其固定 world-up 假设。

## 10. 历史实验：哪些结论可以继承

详细数据和口径见 `/kiri/ffba/docs/dualfisheye_experiments.md`，不要混用不同样本、投影分辨率、匹配图和统计阶段。

### 10.1 时序和 BAE

时序初始化减少典型跳变，但不能保证所有场景都不失败。曾用同一批观测、过滤之前比较，约 124 万观测的 BAE median 8.355→2.768 px、P90 26.593→13.898 px，改善不只是删点造成。

30 帧独立 track 留出：初值 / 固定共享外参 / 自由共享外参 median 为 17.893 / 7.775 / 6.866 px；自由外参典型误差更好，但有限 RMSE 143.17 对比固定 40.35、无效深度 189 对比 162，极端尾部更差。“自由”指一份全序列共享 SE(3)，不是每个 view 独立自由移动。该实验基于早期外观排序初值，不是后续 INSV 或时序实验。

### 10.2 INSV 初值

两批受控留出和完整重建总体支持精确 INSV 投影。完整三轮示例：

| 数据 | 粗估观测 / median px / P90 px | INSV 观测 / median px / P90 px |
| --- | --- | --- |
| OneRS 200 | 722,192 / 1.350 / 3.078 | 954,074 / 0.813 / 2.266 |
| X6 96 | 415,167 / 1.558 / 3.297 | 519,146 / 0.944 / 2.582 |

有些实验只运输原匹配图，没有从空缓存重提所有描述子；投影改善与 Pi3X 新初值变化分开评估。INSV 可改善射线/透视图几何，不保证前馈在每个时间段都更好。

粗 200° 对应的焦距不能与 Mei fx 直接比：近轴导数是粗 theta 模型的 f，Mei 的 fx/(1+xi)、fy/(1+xi)。历史粗估相对 OneRS 中心导数低约 5.6–7.6%，相对 X6 高约 9.9%，没有两批通用修正常数。

源 fx/fy 额外外循环优化，两批变化小于 0.06%，独立收益不稳定。因此正式流程不自动优化源鱼眼内参；不能用普通 pinhole K 优化来完整消除错误源投影造成的空间变化畸变。

### 10.3 GeoCalib 与自标定

- center 共享残余 Brown 畸变、固定焦距曾有有限收益和覆盖损失，自由焦距更差。只矫正 center 会改变这两个 view 的几何，不能当作其余八个 view 也已标定。
- 五视图方案实际试过：固定粗投影及源像素映射，缓存 up / latitude / confidence，拟合两路共享源参数和每时刻重力，再从原图重新投影十视图。网络场拟合成本下降约 31%，但独立重建评价在两批均明显退化，未进入正式流程。
- 用户要求整理后，GeoCalib 实现/入口已经删除，历史产物在 `/kiri/tmp/ffba_dualfish/geocalib_center/`、`geocalib_source/`；不要为“恢复缺少模块”重新加回来。
- 早期基于已有 tracks 的 PyCOLMAP 源鱼眼拟合不等于少量原始鱼眼从零 SfM；四阶畸变候选出现边缘非单调被拒绝，仅焦距拟合也未证明独立收益。少量原图自标定仍是研究候选。

## 11. 真实数据与运行状态索引

### 11.1 03：旧 COLMAP 对比 FFBA + MoGe / FastGS（120 对）

- 原图：`/kiri/insv_data/03/run_fisheye_out/dualfish/`，120 对 1920²。
- INSV：`/kiri/insv_data/03/VID_20260913_174452_00_003.insv`。
- 旧模型：`/kiri/insv_data/03/run_fisheye_out/sfm/`。
- 新对比根：`/kiri/insv_data/03/ffba_compare/`，完整结论看 comparison.md、provenance.json、run_state.json。
- 已完成 FFBA、转换、MoGe、FastGS Original / DiFix / Both；最终 30000 步 PLY 在 fastgs/original 和 fastgs/both。
- 阶段记录：FFBA 23分21.6秒、转换21.3秒、MoGe 5分37.8秒、FastGS 40分55秒，合计70分15.8秒。这是这次 120 对运行，不是所有历史 200 对流程的通用耗时。
- 共同原始匹配、共享 INSV bearings 的极线误差 median 0.06105→0.03944°，P90 0.30185→0.21015°；P95 2.62800→2.63351°，尾部未整体改善。
- 共同36训练视图：Original masked PSNR 25.4324→25.8805 dB、SSIM 0.87147→0.87729；Both 24.8470→25.3370 dB、SSIM 0.85676→0.86474。
- 这是共同训练像素拟合，不是独立新视角/GT pose。旧960²/90°对比新1024²/110°，标定、tracks、mask、尺度不同，不能归因于 pose 单项。FFBA→旧模型全局 Sim3 s≈0.524449，深度损失权重还受任意尺度影响。
- 两套 Both 在所评训练视图上都低于各自 Original，不能据此断言 DiFix 对独立新视角必然更差或更好。

### 11.2 04：上下镜头无人机、天空、全下游（228 对）

- 原始：`/kiri/insv_data/04/04.insv`；运行根：`/kiri/insv_data/04/ffba_run/`。
- result.md、result.json、background_finalization.json 和 run_state.json 证明已完成，包括最终验证和预览。历史 progress.json 的 running 可能是陈旧状态；交接时未发现该实验工作进程，不需自动恢复训练。
- 每秒一对、不限上限，228 对原生3840²，2280 张正式视图。该历史实验用 ground camera1、单路前馈；后来统一命名为 profile=drone。
- BAE 第一轮 2,635,276 观测，FP64 matrix-free，无观测抽样；最终248,630点、1,892,034观测，median/P90 0.9087/2.5197 px，非有限/负深度及 mask 违规均0。
- MoGe 2280个深度文件，2270对齐成功、10拒绝（多为朝天空缺少稀疏地物），文件仍完整；DiFix 1362张=323缓存+1039恢复生成。Original / Both 高斯数2,001,899 / 1,760,051。
- FFBA成功阶段15分50.3秒；最近成功/恢复阶段合计106分50.2秒，不是 fresh 端到端。首次启动到最终阶段结束218分35.1秒，含失败、等待和恢复。不要把这些口径相加。
- 限制：朝天 center 语义天空约99.879%，但65535仅35.94%，因为规则只覆盖 native-invalid 交集；部分云漏分。存在极远稀疏点尾部，未自动清理。
- DiFix 样例有天空植被鬼影，参考方向偏差约43.79°；伪侧视图±90°而真实侧视图±45°，与继承的采样/参考选择限制有关，未发现命名/坐标转换错误。没有全体因果证明，不要擅自改外部管道。
- 本批天空最初复用旧项目，之后才纳入 FFBA 原生能力；不要把本批成功当作最新统一 feature_masks 的完整序列 fresh A/B。

### 11.3 05：双文件 INSV 的桥接失败诊断

- 原始视频在 `/kiri/insv_data/05/`，包括 VID_20260722_152509_00_004.insv 及伴随流；原失败根 `/kiri/tmp/ffba_dualfish/insv_05/`。
- 原始2944×2880，旧成功图片1920²；两路都相对旧图旋转180°。核对时刻0/66/133/199，流绑定和同步正确，最大 PTS 差0。
- 原桥接分数0.60448 / 0.92195 / 1.33600；不改阈值，仅方向纠正的280px初始化对照降为0.10117 / 0.04977 / 0.18905，成功。证据指向倒置输入对前馈的影响，不能笼统归咎原生分辨率或抽帧错配。
- 诊断根 `/kiri/tmp/ffba_dualfish/insv_05_diagnostics/`：diagnosis.json、input_audit.json、raw_correspondence.json、comparison.jpg、calibration_rotation_check.json。
- 已准备200对原生尺寸无损180°正向图片 upright_frames_native/，并提供 upright_mapping.json、upright_images_insv.yaml。标定同步变换，十视图投影像素一致性已核验，不是只旋转 RGB。
- 仅完成初始化方向控制和输入/投影校验；没有在此后自动跑完整05重建及高斯。不要把280px诊断图片当作正式重建源。
- 没有在主代码加入无条件180°旋转、降低桥接门限或普遍自动识别方向。

### 11.4 最近用户手跑 03：200 对，2026-10-19

用户命令：

```bash
nohup python -u run.py --config configs/dualfisheye_insv.yaml \
  --dataset /kiri/insv_data/03/VID_20260913_174452_00_003.insv \
  --output_dir /kiri/insv_data/03/ffba_run_1019/
```

这是不同于11.1的200对原始视频抽帧运行，含当时用户开启的天空和 matrix-free 配置；以其 resolved_config.yaml 为准，不能用现在 preset 默认值反推当时开关。

完整完成三轮 BAE，1 rig / 10 cameras / 200 frames / 2000 images。最终364,434点、1,787,144观测，median 0.757020 px、P90 2.106113 px，非有限/负深度0、mask违规0。固定 sensor 几何误差约3.33e-16，同镜头光心差约1.39e-14；共享基线0.0282413场景单位，不能当米。

| 轮次 | SelectTrack前 SIFT / LoMa tracks | SelectTrack后 SIFT / LoMa tracks | BA+过滤后 median / P90 px |
| --- | --- | --- | --- |
| 1 | 425,708 / 265,420 | 421,002 / 263,559 | 1.1588 / 4.7267 |
| 2 | 290,092 / 175,344 | 288,081 / 174,232 | 0.8716 / 4.1386 |
| 3 | 253,467 / 149,424 | 251,895 / 148,452 | 0.7570 / 2.1061 |

最终来源的独立审计：

| 来源 | tracks | observations | median px | P90 px |
| --- | --- | --- | --- | --- |
| SIFT | 245,857 | 1,253,151（70.1203%） | 0.6742 | 1.8373 |
| LoMa | 118,577 | 533,993 | 1.0199 | 2.7062 |

所有2000图 merged XY 均严格为 SIFT prefix + LoMa suffix；最终模型6,127,232个2D坐标与 merged DB逐点相同。SIFT验证内点行4,574,740，LoMa5,315,797，merged9,890,537。没有发现来源丢失或索引错位。mixed=0在这套独立特征索引/匹配图中正常，不要求一定有混合轨迹。

审计文件：

- `/kiri/tmp/ffba_dualfish/1019_source_audit.json`：数据库与最终模型独立核对。
- `/kiri/tmp/ffba_dualfish/1019_diagnostics/source_errors_by_round.json`、`.log`：只读回填各轮保存模型的角误差。
- 回填 stage=after_ba_and_filters，**不是原来 SelectTrack 后、BAE 前的状态**。三轮 <1°比例分别 SIFT 98.2767/99.2491/100%，LoMa 92.3301/93.8433/100%；最终还有4px过滤，不能用最终100%证明无偏泛化精度。
- 没有修改原运行模型、数据库或报告，也没有为此重新匹配/优化。

原 `/kiri/ffba/nohup.out` 前半段有一次 Insufficient valid static overlap pixels for Sim3 的失败，随后重新启动并完成本次运行。生成本文时该日志已不在工作树（不要依赖它仍存在）；独立审计和运行目录仍在。

## 12. 最近日志修复：为何 0 SIFT

底层 C++ 用 sift_count 同时表示“免于删除的 SIFT 保护边界”，历史日志将其命名为 SIFT / non-SIFT。FFBA 有意传 sift_count={} 让所有来源共同筛选，因此它曾显示0 SIFT和全部non-SIFT。这项 all_sources 策略早于本次双鱼眼重构，不是重构把 SIFT 丢掉。

提交7f20c0f改动：

1. run_select_tracks 继续传空保护表，改为打印基于真实 keypoint 边界的 SIFT-only / prior-only / mixed 前后数；只在该调用抑制误导性 native 两行，保留 Python RefineDebug 覆盖统计。C++选择参数、随机种子、保留轨迹与 pair_count 不变。
2. 双鱼眼每轮 SelectTrack 后、BAE 前复用普通路径的分来源 angular summary，写入 iterations[].angular_errors_by_track_source，stage=after_select_before_ba。
3. [DUALFISH]日志输出 SIFT-only / LoMa-only / mixed 的mean、median、P90、max、有限/非有限计数及低于名义阈值比例。debug_print=false只关闭终端打印，JSON仍保留；普通路径默认日志前缀不变。
4. pixel / normalized过滤配置不计算angular比例，避免把px阈值解释为度。旧完整报告不自动回填；debug参数不进入配置身份。

此诊断额外执行CPU全量角误差统计，不额外分配GPU法方程。真实200对三轮保存模型的回填分别约54/46/39秒；不是免费日志开销，不要把诊断时间算进匹配时间。

新测试验证真实C++选择前后完全等价、SIFT/LoMa/mixed不对称边界、rig几何只读、统计时点/名义阈值、非angular跳过、debug布尔透传、普通日志兼容。旧输入路由测试还显式关闭sky，避免本地preset开关触发未mock的真实天空路径。

## 13. 已知问题和明确未落地的内容

### 13.1 Refinement DB mtime缓存（已发现、未修改）

`ffba/dualfisheye/reconstruction.py::refine_rig_database` 在 config中记录database_size/mtime_ns，之后PyCOLMAP Database.open/close及真实triangulate_points会touch DB元数据。再次同目录运行可能先在配置比较处报 Refinement configuration differs。

03/1019的只读证据：配置记录mtime_ns=1792411467256346727，最终DB=1792411913243221514，size均249,778,176。该行为早于本次日志修复，未改变本次几何结果；但影响缓存重用。

本次没有用os.utime掩盖或修改现有数据，也没有为纯日志修复扩展缓存设计。新增测试只断言debug不进入配置身份，刻意不声称真实重复执行必然缓存命中。后续若处理，不能只把Python只读open换SQLite就认为已解决，真实triangulation也会touch；应设计稳健的输入身份/写后指纹方案并覆盖中断恢复。

### 13.2 其他边界

- 05方向修复是明确数据级workaround，没有自动方向校正功能；其他倒置数据可能仍影响Pi3X。
- 无人机ground_camera自动选择尚无可信元数据实现；当前是显式选择。
- 少量明显离群camera直接drop、仅优化前后baseline长度、110×100横向FOV、轻量LoMa替换，都未作为正式功能落地。
- 源鱼眼内参自动优化 / 小子集从零鱼眼SfM / GeoCalib恢复，不是当前默认流程。
- 双鱼眼VGGSfM rig group尚未正式验证；普通匹配层已有mask支持。
- 本机PyCOLMAP三角化曾无视extract_colors=false并中间提色，最终又提色；冗余有证据但没有改上游controller。
- 与真值无关的自身重投影下降、平滑轨迹、固定基线、最终mask违规0只说明相应一致性，不证明绝对位姿/物理标定正确。
- 修改源投影、mask或初始化参数使用新output_dir，不要删除用户实验或偷偷绕过缓存身份检查。
- 首次生成本文没有触发新实验；后续自动尺寸真实实验见第16节，均已结束。本次交接更新不启动新重建或训练，也没有修改外部CloudInstaProcess项目。
- 用户明确要求极远点过滤先不改；自动尺寸评估保留了远点，只做诊断，不能为改进指标擅自加过滤或丢弃最差图对。
- 极远点的具体审计、已证实的最终角度检查缺口和未验证候选见第18节；不能将此前内存试删说成已落地功能。

## 14. 重要提交与最近验证

| 提交 | 内容 |
| --- | --- |
| 9cbf79d | 首版双鱼眼pinhole rig重建 |
| 55fe7b2 | 时序初始化、完整下游十视图导出 |
| 770ca8a、c47ba21、fe8d5bd | INSV元数据、精确源模型与完整对照 |
| 3192f27 | 正式原始INSV输入、移除GeoCalib试验 |
| 74c11d1、222b5dc | CUDA空闲缓存交接、等价重复计算优化 |
| 6b025ac | SIFT预算4096/2048 |
| b07cc2a、29df291 | FastGS转换、已有图片+INSV标定 |
| 7c5bdcf、7cf0165 | PTS定频采样/天空交接、空人物mask优化 |
| b687920、7568f46 | 地面镜头单路初始化、rig matrix-free |
| f6fc53a | cleanup分支输入/profile结构整理 |
| bef8832 | FFBA原生可选DA3天空 |
| 538135c | 普通/双鱼眼统一可选人物/天空与feature_masks |
| f05cbe1 | matrix-free提升为公共bae配置 |
| 7f20c0f | 真来源SelectTrack日志、双鱼眼逐轮角误差诊断 |
| b1b7304 | 移除公共work_size，源模型推导十视图统一尺寸、FOV/预算/上限和像素单位缩放 |
| e6b9e4c | 补齐COLMAP水印/静止匹配像素容差缩放、缓存policy和真实COLMAP测试 |
| 6acedb2 | README与自动尺寸完整/粗标定质量退化评估文档 |

最近验证（自动尺寸与阈值补丁后；日志修复提交前曾497 passed）：

```bash
/opt/conda/bin/python -m pytest -q tests
# 547 passed, 5 warnings in 40.47s
git diff --check
```

warnings为已知SWIG类型DeprecationWarning、torch kernel覆盖警告和Sparse BSR beta警告。直接不指定目录运行pytest会收集third_party各项目自带测试，曾因LoMa包路径与gluemap tests.helpers导入失败；这不等于本项目tests回归失败，应按README使用tests/。本次交接文档更新未重复跑已通过的GPU套件。

用户曾在两个dualfisheye YAML里临时启用sky和matrix-free，日志修复提交明确排除了这些用户修改及nohup.out。生成本文前它们已不在git diff，当前HEAD也没有包含那两处临时改动。后续以实际git status为准，不重建历史脏文件。

## 15. 常用续接命令

以下是参考命令，不表示本文已经执行了新的任务；输出目录应选未使用的新路径。

```bash
source /opt/conda/bin/activate
cd /kiri/ffba

# 同步图片，粗估源标定
python run.py --config configs/dualfisheye.yaml \
  --dataset /kiri/fish_data/dualfish \
  --output_dir /kiri/tmp/ffba_dualfish/next_images_run

# 原始INSV，按preset均匀抽帧上限
python run.py --config configs/dualfisheye_insv.yaml \
  --dataset /kiri/insv_data/03/VID_20260913_174452_00_003.insv \
  --output_dir /kiri/tmp/ffba_dualfish/next_insv_run

# 05原生正向图片 + 正确旋转标定映射；已迁移的新auto配置，用于复现实验
# 该数据auto2048存在尾部退化；生产延续可复制配置并改pinhole_size为1024
python run.py \
  --config /kiri/tmp/ffba_dualfish/resolution_ab_1019/full05_auto.yaml \
  --dataset /kiri/tmp/ffba_dualfish/insv_05_diagnostics/upright_frames_native \
  --output_dir /kiri/tmp/ffba_dualfish/next_insv05_auto_run

# FFBA正式downstream转换；仅变布局/文件名
python scripts/convert_dualfisheye_for_fastgs.py \
  --input_dir /path/to/ffba_run/reconstruction/downstream \
  --output_dir /path/to/new_fastgs_sfm

# MoGe要用新稀疏模型重新对齐；上下镜头额外加--disable_inverted_filter
python /kiri/CloudInstaProcess/training/thirdparty/depth-predictor/depth_fisheye_moge_pipeline.py \
  --base_dir /path/to/new_fastgs_sfm --masks_dir masks \
  --moge_root /kiri/CloudInstaProcess/training/thirdparty/MoGe \
  --pretrained /data/models/Ruicheng/moge-2-vitl-normal --device cuda

python /kiri/CloudInstaProcess/training/thirdparty/FastGS-Pano/run_pipeline.py \
  -s /path/to/new_fastgs_sfm --output_root /path/to/new_fastgs_output \
  --masks masks --depths moge_fisheye_aligned/aligned_depth_npy \
  --depth_l1_weight_init 1.0 --depth_l1_weight_final 0.01 \
  --frame_gpu_budget 120 \
  --difix_repo /kiri/CloudInstaProcess/training/thirdparty/Difix3D \
  --difix_model /data/models/nvidia/difix_ref
```

新agent开始工作时先检查分支、git status、用户最新要求和目标run的resolved_config / summary /最终报告。若只讨论方案或交接，不自动启动这些耗时命令。保留历史结果，后续实验明确区分fresh运行、缓存复用、恢复、共同观测对照和独立留出。

## 16. 最新实施：自动投影尺寸与真实质量评估

### 16.1 已实施规则

用户批准在新分支移除work_size、加入源最大边预算/自动尺寸/手动尺寸/输出上限/FOV，缩放像素阈值，补README和测试，再跑真实数据评估；明确暂不修改极远点过滤。分支从cleanup创建，三个提交见第14节。

```yaml
dualfisheye:
  source_max_side: 0     # 虚拟源采样预算；0原生，保长宽比，不放大较小源图
  pinhole_size: 0       # 0自动；正整数手动精确指定十视图统一边长
  pinhole_max_size: 2048 # 0无上限；手动尺寸超过正数上限会报错
  pinhole_fov: 110.0    # 正方形输出HFOV/VFOV，范围(0,180)
```

源数组与标定保持原生分辨率。source_max_side只按长边计算等比采样预算，不写resize副本；例如2944×2880用1920预算，对应约1920×1878。自动规则取两物理镜头、两轴预算后的最大源光轴角密度a：粗等距模型f，Mei为f/(1+xi)，计算S=2a·tan(FOV/2)，向上对齐16后应用上限。手动尺寸精确生效。

这是光轴附近一比一的采样基准，尚未实现五视图全域Jacobian统计或质量最优搜索。05真实模型2661.943→对齐2672→cap2048；预算1920/FOV110得到1744；预算1920/FOV90得到1216。1920²粗模型在110°为1648，在90°为1152。后几项只验证计算，不代表已跑对应质量实验。

最终尺寸先决定，再直接从源鱼眼一次remap生成，**没有先投影2672再resize2048**。prepared_manifest内部work_size/work_intrinsics是实际结果，不是仍支持旧公共work_size。新projection_resolution审计写入manifest、resolved_config.run和summary；标定、预算、尺寸、FOV、容差policy改变会使相关缓存失效。

工作像素容差按实际fx/旧1024、110°fx缩放：SIFT/LoMa几何验证及水印/静止匹配容差、三角化merge/complete、工作PnP接受阈值、pixel过滤、最终4px过滤、BAE Huber和负深度惩罚、人物10px膨胀。角度、归一化量、Pi3X280坐标、源图像素和模型内部阈值不缩放。静止匹配过滤仍未开启，watermark_border_size等比例不缩放。普通pinhole默认语义保持。

手动1024真实兼容检查：4个时刻/40投影视图JPEG和valid/person mask逐字节等同旧版，K/源标定/视图关系相同；这验证投影兼容，不承诺随机重建pose逐位相同。最终全套547 passed，5已知warnings，40.47秒。

### 16.2 完整05、200对、真实INSV标定

实验根目录：`/kiri/tmp/ffba_dualfish/resolution_ab_1019/`。实验在2026-10-19 UTC完成，用户北京时间为19日夜间至20日凌晨。旧基准`/kiri/tmp/ffba_dualfish/insv_05_upright/`；新结果`full05_auto/`。两边相同2944×2880原生正向源图、真实源标定、2000视图身份、110°、匹配预算，工作K像素项严格2倍，完整独立重跑各阶段。

| 指标 | 旧1024 | 自动2048 |
| --- | ---: | ---: |
| 固定原图匹配中位角误差 | 0.04405° | 0.04665° |
| 固定原图匹配P90角误差 | 0.33102° | 0.59601° |
| 角误差≤0.5° | 91.066% | 89.331% |
| 固定跨视图源像素median/P90 | 3.056/29.141 | 3.122/29.842 |
| 跨视图失败/固定分母 | 357/54469 | 441/54469 |
| 最终点/观测 | 358201/1274074 | 374983/1336349 |
| 自身重投影median/P90，等效1024像素 | 0.705/2.017 | 0.682/1.997 |
| pipeline时间 | 43.29分钟 | 66.12分钟 |

两边均200 Frame/2000 Image/10 Camera，mask违规/非法负深度为0，正式下游2000images+2000masks+2000sky masks均可携带验证通过。更高像素增加实际处理、mask/导出/校验成本；配对数接近，SIFT60613→60772、LoMa47623→47680。不能说自动方案更快。

**结论：当前完整05自动2048出现尾部几何一致性退化；不能用更多点或更低拟合误差覆盖这个结论。** 原图证据为独立提取SIFT的96对、13947固定对应，不用旧匹配DB或被评价的最终pose选择；相同真实源模型只评分。按镜头/时间跨度分层、整图对bootstrap500次：P90差+0.26499°，描述性95%区间[+0.00912,+0.45922]；≤0.5°差-1.7351pp，区间[-4.5788,-0.0227]，median区间跨0。图对共享图像，非正式非劣效检验。

共同feature-mask域保留13628对应，P90也0.28592→0.52550°；交集选择不用最终pose/误差，但sky生成依赖各自initial rig。主评分始终保留13947分母。旧预BA图的20000轨迹补充测试会偏向旧图；非法/非正支撑深度与测试失败按共同分母计inf，不能只报finite均值。

定位：≤0.5°净损242对应（251变坏、9变好），前镜头capture165↔166一对512对应贡献198，即81.8%；该对P90 0.19018→0.94300°。两边相同bridge1、分块0–119/115–199，已有149及153–169前后预测不一致且无恢复；新旧初值不同，不能单独归因于cap、比例、Pi3X、mask或BAE。frame150/151稀弱且原图评价局部样本少，不足证明该处精度。没有删除坏对改善指标。

### 16.3 无INSV标定的粗模型控制

最初均匀30对的manual1024在原bridge门限失败，最佳0.2469>0.2，116.56秒；auto未启动。保留`coarse30_manual1024.log`及execution/selection，不给失败初始化打质量分。之后以前30连续对建立能通过的1024基准，再跑同输入auto；未放宽门限，也未反复换子集寻找满意结果。

两份连续30重建都使用粗源模型，无INSV参数进入投影/初始化/匹配/BA；工厂标定只用于评价原图bearing。输出`coarse30_contiguous_manual1024/`、`coarse30_contiguous_auto/`。

| 指标 | manual1024 | auto2048 |
| --- | ---: | ---: |
| 原图角误差median/P90 | 0.371806/2.923151° | 0.377422/2.994812° |
| ≤0.5° | 58.7531% | 58.2309% |
| 最终点/观测 | 54652/169022 | 55632/174855 |
| pipeline时间 | 8.42分钟 | 11.59分钟 |

固定84对/15703对应，工厂射线只作评价。500次配对描述性区间：median差[-0.00225,+0.01399]°，P90差[-0.00872,+0.12391]°，≤0.5°差[-1.10084,+0.14081]pp，均跨0，不能证明稳定提升或无损。旧粗模型图轨迹跨视图结果混合。均30帧/300图/10cam、mask违规与非法深度0、下游图片和两类mask完整；绝对数值不与完整200真实标定表横向比较。

### 16.4 版本边界、证据和任务状态

完整200从b1b7304启动，其匹配全部结束后才应用e6b9e4c水印/静止容差补丁，后续两组连续30使用最终代码。已审计全量固定内点图：LoMa没有新增水印分类的可能；SIFT仅1对29内点改标签、内点索引不变。调度不读取标签，known-pose三角化实际ignore_watermarks=False，安装版本的正反例验证改标签本身不改变该图三角化输入。不能声称任意fresh随机RANSAC重跑逐位相同。

- 仓库完整报告：`/kiri/ffba/docs/adaptive_projection_evaluation.md`；README已写配置迁移和05尾部退化。
- 外部完整汇总：`resolution_ab_1019/RESULTS.md`；方法/命令：`EVALUATION_PLAN.md`。
- 评分JSON：`evaluation_full05/resolution_quality_report.json`、`evaluation_coarse30_contiguous/resolution_quality_report.json`。
- 回归定位：`full05_regression_localization.json`、`full05_regression_stage_errors.npz`、`full05_regression_pair_relative_geometry.json`。
- 输入一致性/冻结校验/退出码：`input_and_projection_control.json`、`coarse30_contiguous_input_and_projection_control.json`、`frozen_full05_evidence_integrity.json`、`all_execution_statuses.json`。
- 2672/2048、预算与实际K记录在对应prepared manifest/resolved config/summary；不要从文件名反推实际参数。

完整200与连续30两份均exit0，均匀30保留真实失败，全部本次GPU/CPU评估已结束，无待跑变体。没有物理pose真值，没有本轮高斯渲染比较；这些是固定原图几何一致性结果。远点未过滤，>10轨迹稳健直径的点旧22、新28，只做诊断。用户仍要求极远点过滤先不改。

## 17. 当前讨论：自动尺寸下降、cap与源长宽比

截至本次交接更新只讨论，未启动额外实验或更改几何策略。

1. cap先决定最终S，再用S生成映射、K和工作图；没有2672→2048额外resize，源2944×2880也未拉成正方形。能排除的是这类二次缩放机制；未实测未限幅2672，不能声称cap对结果完全无影响。
2. 源图非1:1不要求输出pinhole继承该比例。输出由目标HFOV/VFOV、fx/fy和像素形状定义；当前HFOV=VFOV且fx=fy，正方形是自洽选择。源的宽高、主点、两轴焦距和有效边界在源模型中处理。若单独采用110°×100°且fx=fy，应W/H=tan55°/tan50°≈1.198，而非2944/2880≈1.022；这项尚未实现。
3. 按源角密度选尺寸使采样预算有解释，不等于优化最终SfM质量。当前算法仅光轴附近；针孔边缘采样与中心不均匀，统一S无法让全域等密度。相同110°的1024/2048角覆盖和几何拉伸规律一致，主要改变采样。
4. Pi3X仍280，从不同工作图resize会得到略不同像素；LoMa有自己的内部尺寸。固定特征预算下，高分辨率会重新分配选点并改变对应图，未必提供旧约束的严格更精确超集。初值、语义mask和局部BA解也随完整流程改变。这些是机制候选，不能当成已证实根因。
5. 若用户要继续归因，较有信息量的控制是固定同一套初始pose和源域语义mask、同样候选对/预算，再比较1024/2048的特征与BA结果；另将Pi3X工作输入与正式输出分辨率解耦作为独立变体。尚未执行，不要默认追加小时级实验，也不要直接取消cap/改宽高比并宣称问题解决。

## 18. 待处理：极远3D点与最终低视差track

### 18.1 状态与用户边界

用户在检查`/kiri/tmp/ffba_dualfish/insv_05_upright/reconstruction/sparse/`时发现少量点远离场景，并问：已开天空mask为何仍出现、能否排除、是否影响BA refine质量。之后用户明确要求本轮尺寸改造中“极远点过滤先不改”，现在仅要求补充交接记录。

**尚未实施新过滤。** 已做的只有历史只读几何审计、同轮点轨迹追踪和内存副本诊断；没有改原始模型/数据库/报告，没有将试删模型写盘，也没有为远点处理重跑BA或高斯。下述策略是后续待验证方向，不是已启用参数或已批准的新实验任务。

### 18.2 05旧1024基线的量化证据

被审计模型是旧`insv_05_upright`，358201点、1274074观测、200时刻×2镜头=400个物理光心。十个虚拟相机按物理光心理解，不能把同镜头五视图当作五个独立平移基线。

距离用“点到最近物理光心”衡量，并以轨迹稳健直径归一化：`D=2×P90(||C−median(C)||)=69.85936`。这是SfM任意场景单位，不能解释为米；`10D`仅为审计中定义极端尾部的标签，未作为正式删除门限。

- 最近光心距离：中位2.8538，P99为27.6287，最大4992.055（约71.46D）。
- 超过10D：22点、50观测，约占0.00614%点、0.00392%观测；20点来自LoMa、2点来自SIFT。此单数据来源占比不能推论LoMa普遍错误。
- 22点中14点最终最大有效三角化角小于1°，20点不足3个capture支持。
- 所有最终观测均通过已有feature_masks；没有命中天空mask排除区。此结果说明没有已知mask违规，不能证明天空没有漏分或所有对应都正确。天空mask也不约束非天空特征的深度可观测性。
- 自动2048评估的同类尾部计数为28，但没有对这些新点逐一复做同轮追踪；不能把旧模型的每个具体成因直接套到这28点上。

### 18.3 已证实的流程缺口与实例

目前`ffba/dualfisheye/reconstruction.py::refine_rig_database`每轮三角化使用`triangulation.min_angle=tri_min_angle`（默认1°），之后依次SelectTrack、BAE、angular/pixel重投影过滤、重复观测去重；**最终保留track没有重新检查三角化角**。重投影角误差衡量观测与预测射线的一致性，三角化角衡量多条观测的有效视差，二者不能互相替代。仅小像素误差不保证深度可靠。

最远点`point_id=1541044`在同一第3轮`triangulated_3`→最终`sparse`中可追踪，最终track是原track的子集：

| 指标 | 同轮三角化快照 | 最终 |
| --- | ---: | ---: |
| track观测数 | 7 | 2 |
| 原track/最终track最大几何三角化角 | 1.247026° | 0.004417° |
| 到最近物理光心距离 | 2310.260 | 4992.055 |

最终两条观测来自`camera2/left/capture_000160.jpg`和`capture_000161.jpg`，重投影误差约1.593/1.195px，均通过feature mask。只取这两条最终保留观测、在三角化快照的旧几何下计算，最大角已仅0.009442°；原track较大的角度支持后来没有保留下来。

这证明存在“BA改变几何及后续删观测后，有效视差退化、远点仍保留”的实例。仅凭这两个快照不能精确断言某条观测由哪一步先删掉，也不能证明所有极远点都出自同一机制。低视差使深度弱约束，点可以变得极远而仍有小重投影误差；同镜头五视图只有旋转，共视不会凭空增加平移视差。

### 18.4 仅内存的1°试删：已做与未证明

历史脚本复制`pycolmap.Reconstruction`到内存，对全部point IDs调用`ObservationManager.filter_points3D_with_small_triangulation_angle(1.0, ...)`：

- 删除2248点（0.62758%）、5638观测（0.44252%）。
- `>10D`点由22降到8；有14个被删除，另8个不能靠这条1°规则去掉。
- 删除来源为1284个SIFT点、964个LoMa点；被删除点最近光心距离中位约6.23，说明该规则也删除场景附近的弱视差点，不是距离专用过滤。
- 结果`not_saved=true`，未写出新重建、未再运行BAE，也没有验证对pose收敛、场景覆盖、薄结构/远处真实物体或下游高斯的收益和损失。1°是候选诊断基准，不是已验证最优阈值。

**目前没有证据证明这些极远点导致BA整体质量下降，也没有证明滤掉它们会改善质量。** 极端尾部观测占比很小，只能作为量级参考；不能据此证明其完全无影响。它们也不应被直接当作自动尺寸回归的已确定原因。

### 18.5 后续候选与证据路径

待用户要求继续后，可优先验证BA及删观测之后的最终三角化角复检，再考虑跨时刻支持数、深度不确定性或按轨迹尺度归一的距离约束。需要保留未过滤基准、完整过滤统计和相同证据的受控比较，区分仅清理输出与加入每轮refine loop的效果；不能仅凭点云看起来紧凑或自身拟合误差下降宣布pose更准。避免直接使用固定米数裁切，或把所有真实远处物体一律视作异常。

审计目录：`/kiri/tmp/ffba_dualfish/insv_05_far_audit/`。

- `far_point_audit.json`：全部距离/角度/track/来源/mask统计、内存1°试删结果。
- `top_point_same_round_trace.json`：同轮三角化与最终track的逐点对应证据。
- `point_metrics.npz`：每点指标，供复查，不是过滤后的模型。
- `audit_far_points.py`、`trace_top_points.py`：历史审计脚本；运行前检查其中基准路径，不自动重跑。
- `farthest_observations.jpg`、`top5_two_observations_with_feature_masks.jpg`、`top5_two_observations_zoom.jpg`：原观测和mask可视化。

当前交接仅记录问题与证据，正式代码和既有结果保持原状。
