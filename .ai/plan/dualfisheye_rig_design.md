# 双鱼眼输入与 pinhole rig 重建设计

日期：2026-10-13。工作分支：`codex/dualfisheye-rig`，基于 `main` 的 `4def3fc`。

状态：实验性 lite 路径已实现，并完成 200 对测试数据的分阶段重建验证。统一入口已接入；完整试验在分阶段脚本上运行，尚未从空缓存复跑统一入口。INSV投影 A/B、源焦距外循环与 GeoCalib center 对照已完成；少量图片从零鱼眼SfM自标定与 VGGSfM rig group 仍待验证。

## 已确认的输入和目标

- 数据来自影石相机 INSV 的前后视频流抽帧，前后同名帧代表同一采集时刻。
- 当前测试集为 `/kiri/fish_data/dualfish/`：`camera1/`、`camera2/` 各 200 张，200 对同名图片，无未配对图片。按前路 `camera1`、后路 `camera2` 配置；目录及镜头身份需要显式记录。
- 暂无鱼眼内参、畸变和前后镜头外参。`gyro.txt` 的重力信息不进入本次实现。
- 最终特征提取、匹配、几何验证、三角化和 BAE 均在 pinhole 视图上执行。原始鱼眼是投影和 mask 的源数据。
- 第一条端到端验收路径为 `lite` 的 SIFT + LoMa-B + BAE；VGGSfM 的 rig group 适配放到后续阶段。
- 复用 PyCOLMAP 的相机、Rig、Frame、数据库、几何验证、三角化和模型读写。最终优化后端仍为 BAE，需实现 rig 参数化。

## 投影与相机模型

### 固定布局

每个鱼眼生成五个视图，每个采集时刻共十个。各视图的水平、垂直 FOV 均为 110°，使用方形图片。

| 视图 | 镜头局部朝向 |
| --- | --- |
| `center` | 正前方，不旋转 |
| `left` | 向左 45° |
| `right` | 向右 45° |
| `up` | 向上 45° |
| `down` | 向下 45° |

使用 OpenCV 坐标：X 向右、Y 向下、Z 向前。若 `R_lens_from_view` 将视图射线变换到镜头坐标，则上述旋转依次为 `I`、`Ry(-45°)`、`Ry(+45°)`、`Rx(+45°)`、`Rx(-45°)`；pose 组合使用其逆变换。

前后视图的实际重叠取决于安装方向、鱼眼有效范围和场景遮挡，不把视图名称相反当成精确重合。投影中的旋转、矩阵方向、像素中心和图像方向需要通过射线往返及真实图片预览验证。

### 两类内参分别管理

- **源鱼眼内参**：前后镜头各一套，整个序列共享；不得逐帧估计不同标定。
- **工作 pinhole 内参**：由投影尺寸和 FOV 确定。首版固定，不用 Pi3X 或 MoGe 的预测替换。
- 首版工作尺寸建议 1024×1024，可配置；`f = W / (2 tan(55°))`，该尺寸下约为 358.5 像素。主点和像素中心约定须在投影、resize/crop、匹配、BA 中一致。
- Pi3X 使用经过其输入 resize/crop 换算的已知 pinhole K 作为条件。它输出的 K 可以用于诊断，不能视为原始鱼眼标定。

### 未知鱼眼标定的边界

`OPENCV_FISHEYE` 是优先尝试的源相机自标定模型，但必须验证实际实现的有效视域和射线往返；不能假定它自动支持原始鱼眼全部超过 180° 的范围。

第一版先用可配置的粗投影：估计每路共享圆心和有效半径，使用等距映射及名义 FOV 初值。若先取 200°，应明确记录为假设，而非测量结果。黑色场景内容不能仅因颜色接近黑色就被判定为圆外区域。

自标定是用户同意验证的可选实验，不作为基础流程的前置步骤。实现时可选少量有视差、覆盖不同成像半径的时刻：粗投影取特征 → 通过 remap 返回源鱼眼像素 → 使用有效模型做小规模 SfM/BA → 检查标定 → 重新投影。映射回鱼眼仅限此校准支路；最终主流程仍使用 pinhole。

鱼眼投影误差已写进工作图像，普通 pinhole BA 不能完整补偿它。可选自标定以桥接成功率、静态 tracks、留出数据误差和耗时比较收益。

## mask

必须生成并使用两类排除区域：圆外/投影无效区域，以及人物区域。内部统一使用 `valid = projection_valid & ~person_mask`，导出 COLMAP mask 时白色允许、黑色排除。

- 参考 `/kiri/CloudInstaProcess/training/thirdparty/pano-capturer-remover/remove_capturer_dual_fisheye.py` 中 `ZhengPeng7/BiRefNet-portrait` 的预处理、人物细化和 mask 映射做法，编写适配本项目的模块。
- 对象为全部人物，不能照抄该项目只选择一个拍摄者的逻辑。人物推理的视图/检测方式、阈值和扩张量在样例预览后确定为配置。
- 人物 mask 在源鱼眼与投影视图间使用相同的几何映射，缓存可追溯到源图、标定、模型和配置。
- SIFT/LoMa 应在有效区域内选点；尽量在 top-k 选点前排除 mask，避免人物占用特征预算；描述子、keypoints、matches 的索引始终一致。
- Stage A 的重叠点图对齐同样排除人物和无效像素。置信度归一化、分位数、拟合和误差统计应只使用有效区域，不能仅在最终点云上删除人物。
- 当前 Pi3X 没有空间 RGB mask 输入；`mask_add_*` 是条件注入选择。首版建议保留原 RGB，在几何对齐阶段使用 mask。人物仍可能影响前馈 pose，输入填充作为后续单独实验。

不扩展到人物补绘、天空处理或重力摆正。

## Stage A：两路主干和少量桥接批次

### 两路独立初始化

前、后路分别选择固定的工作视图，各自运行当前 DINO 排序、分块、Pi3X 和重叠 Sim3 对齐。首选两路 `center`，合计 400 张主干输入；如果后 center 严重被人物遮挡，可配置背景更丰富的固定侧向视图，之后按已知旋转转换为镜头 pose。

图片身份、采集时刻、镜头、虚拟视图分别记录。排序仅影响调度和块组成，不改变这些身份。当前 `interleave` 分块不等于按真实时间直接切片。

### 桥接批次

当前 Sim3 对齐依据重复图片的同像素点图对应。同步的前后图片不是相同图片，不能直接充当 overlap。

桥接批次包含：

1. 与前路某个主干块完全相同的锚点图片。
2. 能形成静态共视链的前、后侧向投影视图。
3. 与后路某个主干块完全相同的锚点图片。

预期连接为 `前主干视图 ↔ 前侧向 ↔ 后侧向 ↔ 后主干视图`。以 masked 静态匹配和有效区域检查连接；不能仅依赖 DINO 相似度或 Pi3X 输出了 poses。

首轮建议尝试 2～3 个桥接批次，每批 6～10 个时刻、每时刻必要的 4～6 个视图，具体数量由共视、视差及显存决定。优先选择人物遮挡小、背景丰富、时间位置不同的片段。

桥接块通过重复前图对齐到前路坐标系，再通过重复后图将后路变换到同一坐标系。新调度按真实 image ID 建立 overlap 边，不能套用当前“相邻块末尾/开头各五张”的默认连接假设。

先用可靠的桥接结果建立对齐，其他批次用于检查一致性。桥接的有效像素、静态匹配、残差、Sim3 尺度和不同批次差异均记录。没有可靠桥接时明确报告初始化失败，不默认为两光心重合，也不直接将同步的前后相机中心当成同一个点来拟合 Sim3。

### 桥接结果的生命周期

用户确认桥接 camera 可在对齐后丢弃，具体实现为：

- 保留它们导出的坐标变换、质量记录，以及统一坐标系后的主干结果。
- 桥接批次的辅助 pose/depth 副本和临时 camera 不进入最终优化变量或模型身份表。
- 如果桥接使用正式十视图中的某张图，删除的是辅助推理副本；该正式图仍进入 Stage B。
- 如使用额外投影方向，它们标为 `initialization_only`，不得出现在最终数据库、tracks、Rig/Frame 或图片计数中。

主干预测深度只属于实际推理的视图；不能把 center 的深度图直接复制给另外四个方向。需显式记录逐视图 depth 可用性；无深度视图的后续调度使用几何/匹配方式。

## Rig、Frame 与共享外参

### 参数化

使用 world-to-camera 变换：

```text
T_view_from_world(t)
  = S_view_from_lens · E_lens_from_rig · T_rig_from_world(t)
```

- `S_view_from_lens`：投影决定的固定旋转、零平移；同一镜头五个视图始终共光心。
- `E_front_from_rig = I`：以前镜头定义 rig 参考系。
- `E_back_from_rig`：整段序列共享一份 SE(3)，包含前后相对旋转和平移，可在 BAE 中联合优化。
- `T_rig_from_world(t)`：每个采集时刻一个 pose，全部十个工作视图共同约束它。

统一前后坐标系和尺度后，每个同步时刻提供 `E_t = T_back_from_world(t) · inverse(T_front_from_world(t))`。在 SO(3) 上处理旋转，结合平移、残差和轨迹质量剔除离群项，初始化共享外参。不能直接平均世界坐标下的相机中心差，也不能逐元素平均旋转矩阵。

外参平移使用场景单位；无度量标定时不声称基线为多少毫米。固定观测支持充分的时刻参考系并使用非退化的跨时间尺度约束处理 gauge，不能固定尚未知的前后基线来定尺度。首帧可能是前馈离群 pose，不能无条件固定它。

### PyCOLMAP 表达

源数据概念上是两个物理镜头。工作重建则有一个 Rig、十个虚拟 camera/sensor、每个采集时刻一个 Frame，Frame 包含对应十个正式 images。各 sensor 使用可区分的身份；即使 K 相同，也不能把同一个 camera/sensor ID 当成十个同帧观测。

每个虚拟 sensor 的 `sensor_from_rig` 由 `S · E` 得到。优化后统一更新这些派生外参；不能将十个 sensor 的外参各自作为自由变量优化。相同 K 可复制给多个 camera 对象，但共享和固定策略由本项目明确管理。

BAE 的观测需保留 `image_id`、`frame_index`、`lens_index`、`view_index`、`camera_id`、`point_index` 和像素坐标。图像和 Frame 的 ID 不再假设相同；每个 Frame 的 pose 只读写一次。

### BAE 变量与验证顺序

最终允许优化：每时刻 rig pose、三维点，以及一份共享后镜头外参。首版固定工作 pinhole K 和镜头内部投影关系。

先验证固定共享外参的 rig BAE，再打开共享外参优化。优化后检查同镜头共光心、固定虚拟旋转、前后外参全局一致，以及 PyCOLMAP 写出/读回后的 poses。源鱼眼内参不属于最终 pinhole BAE 的变量。

## Stage B 的匹配、预算与 tracks

- 正式参与后续重建的是每时刻十个视图，当前数据共 2000 张；辅助桥接预测不增加最终图像数量。
- 候选 pair 按采集时刻、真实相机位置、视锥和有效图像区域召回。现有默认 30° 视轴阈值不能直接复用，会排除本布局中有交集的侧向视图。
- temporal window 和 LoMa 序号偏好按采集时刻计算，不能将十张展开后的扁平图片索引当成十个连续时刻。
- 特征预算需要下降。首版建议 center 的 SIFT/LoMa 上限为 2048/1024，侧向为 1024/512，均可配置；数值属于待测默认，不是已验证的最优值。降低 keypoints 主要减轻匹配、缓存和 BA，模型骨干耗时未必同比下降。
- 同一源镜头、同一时刻的重叠投影观测应记录源像素身份，避免重复支持虚增；去重或 ownership 策略需保护真实的跨镜头共视。桥接的共视检查保留必要重叠，不能被唯一归属 mask 切断。
- 同一鱼眼同一时刻的多个虚拟视图没有平移基线。track 统计与筛选记录独立采集时刻和真实光心，不能仅凭虚拟图片观测数判断三角化支持充分。
- 前后同帧匹配只在真实共视时利用两镜头基线；跨时间静态 tracks 是主要重建约束。SIFT 和 LoMa 的真实 tracks 继续进入共同 SelectTrack 与 BAE。

## 实施顺序与验收

| 阶段 | 交付 | 验收条件 |
| --- | --- | --- |
| 1. 数据与投影 | 配对输入、显式身份表、粗标定配置、十视图 remap、valid/person masks、缓存与预览 | 原始数据保持完整；配对缺失可报错；朝向和 ray 往返正确；mask 与图像同坐标；真实样例人工可检查 |
| 2. 两路与桥接初始化 | 独立主干调度、已知 K 条件、masked Sim3、桥接身份和质量报告、共享外参初值 | 同图 overlap 对齐；前后统一尺度；多个桥接结果一致；辅助预测删除后正式图像映射完整 |
| 3. 固定外参 rig 重建 | PyCOLMAP Rig/Frame seed、mask 特征、按 capture 召回、SIFT/LoMa 数据库、rig BAE | 多视图严格绑定；无伪平移基线；mask 内无观测；数据库/seed/过滤/写回保持同一身份；小子集全链路通过 |
| 4. 共享外参优化 | 后镜头共享 SE(3) 变量、残差/Jacobian、gauge、统一写回 | 合成非零基线场景上验证恢复和数值 Jacobian；真实子集比较固定/优化外参，误差改善且 rig 不被拆开 |
| 5. 质量与成本实验 | 200 对全流程、可选鱼眼自标定 A/B、后续 VGGSfM 适配 | 比较静态有效 tracks、覆盖、留出误差、桥接一致性、轨迹、耗时和峰值内存 |

关键几何、身份映射和 solver 改动需要针对性测试；同时运行原有测试，保证普通 pinhole 输入路径可用。合成几何测试不能替代真实投影、人物 mask 和桥接质量检查。

## 尚需数据实验确定的内容

这些是可配置初值和验收内容，不阻止开始阶段 1：

- 每路圆心、半径、名义 FOV 和粗投影误差；是否能由可选自标定改善。
- 人物 mask 的漏检、边界扩张，以及后路主干是否采用 center。
- 桥接片段、视图组合、数量和质量阈值；前后侧向实际共视是否足够。
- keypoint 预算、pair 召回规模和 2000 视图的实际资源消耗。
- 前后平移的可观测性，以及共享外参优化相对于固定初值的收益。

若真实数据的投影或桥接不能通过验收，定位到该阶段修正；不会用后续 BAE 收敛或漂亮点云替代这些检查。

## 实施与验收状态

- [x] 从干净的 `main` 创建 `codex/dualfisheye-rig`，在该分支记录设计。
- [x] 核对 README、Stage A、seed 和 BAE 现有的单相机/独立 Frame 假设。
- [x] 核对数据：200 对同步同名帧，无缺配。
- [x] 激活 `/opt/conda/bin/activate` 后可发现 numpy、OpenCV、torch、transformers、PyCOLMAP、PyGlueMap、PyPose 和 PyYAML。此检查不等同于 GPU、权重或端到端运行验证。
- [x] 配对、共享粗标定、十视图 remap、BiRefNet 人物 mask、缓存和预览。
- [x] 两路 Pi3X、已知 K 条件、masked Sim3、桥接初始化、共享外参初值和局部同步 pose 恢复。
- [x] mask SIFT/LoMa、按 capture 调度、原生 Rig/Frame、tracks 去重、最终 rig BAE。
- [x] 非零基线合成恢复、固定/自由外参、Lie 更新数值 Jacobian、模型写出读回。
- [x] 完整 200 对数据的分阶段重建；共享外参固定/优化的真实小集对照。
- [x] 可选自标定拟合试验与外圈单调性拒绝。
- [ ] 从空缓存完整复跑统一入口；源标定投影的独立 A/B；VGGSfM rig 适配。

## 2026-10-13 实际验收记录

结果根目录：`/kiri/tmp/ffba_dualfish/`。原始输入保持完整。

| 内容 | 结果 / 目录 |
| --- | --- |
| 投影及 mask | `prepared_1024/`：200 对、2000 张 1024 工作图及 mask；231.9 s |
| 两路初始化 | `init_center200_recovered/`；复用相同 Pi3X 预测重跑新版恢复逻辑，与最终试验 seed 完全一致 |
| 桥接 | 三批各八个锚点；最佳批次归一化误差和 0.100，其余为 0.218 / 0.291，未平均入最终初值 |
| 全量匹配 | `match_full200/`：SIFT + LoMa；LoMa 执行 47,512 对，中心/侧向预算 1024/512 |
| 初始化对照 | `match_full200_recovered/` 沿用上述匹配图，更换 rig 初值；恢复 capture 0、58、62、63、80–83，排除后路 145–169 的漂移 |
| 最终结果 | `loma_full200_recovered_rig/sparse/`、`points.ply`、`structure_aligned.png`、`refinement_report.json` |
| 最终覆盖 | 1 Rig / 10 cameras / 200 Frames / 2000 images；每时刻至少 527 个保留观测 |
| 最终几何 | 261,969 点 / 722,325 观测；中位 1.335 px，P90 3.064 px；非有限或负深度为零 |
| mask | 最终 tracks 在导出 mask 的排除区域内观测数为零；这不是人物检测无漏检的保证 |
| rig 约束 | 同镜头共光心误差 < 7e-14，固定 sensor 变换误差 < 5e-16；二进制模型读回保持正确 |
| 轨迹 | 使用中位时间步长六倍检查，原有八帧局部跳变消失；轨迹 PCA 最小/最大轴标准差比约 0.013 |
| 最终 BAE | 三轮三角化 + 每轮 20 次 BAE，约 569 s；三角化前后 pose / 共享外参变化均为零 |

点云显示的轨迹平面对齐只用于预览，不修改 COLMAP 的世界坐标，也未使用 gyro 或引入重力约束。
同一 track 同镜头同采集时刻保留一个观测，并要求至少两个独立采集时刻；尚未实现全局源像素合并跨 tracks 的去重。

真实 30 帧固定/自由外参对照使用同一份三角化后静态 tracks、相同初值和 20 次 BAE：
固定外参中位误差由 9.56 降至 2.73 px，自由外参降至 2.63 px，P90 分别为 13.42 / 12.61 px。
这是一轮优化、过滤前的比较，不能与最终过滤后的误差直接比较。记录为 `rig30_fixed_vs_free.json`。

自标定支路记录在 `calibration200_proposal/` 与 `calibration200_focal/`。
四阶畸变拟合虽降误差，却在 >85° 的外推区不再单调，已拒绝；焦距模式生成了可用的数学映射候选，
两镜头 fx/fy 约为 600–607 px，源空间拟合统计由 1.209 降至 0.818 px。
这是训练 tracks 上的拟合，50 次迭代未达到 Ceres 收敛判据，不构成独立标定或 pinhole 质量改善的证明，最终模型仍用默认粗投影。

最终检查：`python -m pytest -q tests` 为 126 passed；新双鱼眼模块、脚本和针对性测试通过 Ruff；全项目 Python 编译与 `git diff --check` 通过。
126 项包含原有 pinhole 工作流回归和双鱼眼关键几何测试。验收从最终二进制重新读回，再核对完整覆盖和重投影统计。

## 后续对照：时序初始化、下游导出与 BAE 留出验证

完整 200 对数据的时序初始化使用相同的投影、K、Pi3X、120 张分块上限和 5 张 overlap。
`sequence_order=temporal` 采用连续时序分块，`appearance` 保留原 DINO 调度。
两种策略会同时改变块内顺序和块成员，因此本实验比较完整调度策略，不单独归因于排序。
以下为尚未进行同步后路 pose 恢复的初始化统计；步长均除以各自序列的中位步长。

| 指标 | appearance | temporal |
| --- | ---: | ---: |
| 前路超过六倍中位步长的边数 | 7 | 0 |
| 前路最大步长倍数 | 41.81 | 3.41 |
| 后路超过六倍中位步长的边数 | 0 | 0 |
| 后路最大步长倍数 | 5.12 | 4.66 |
| 前路分块对齐 normalized residual | 0.0608 | 0.0980 |
| 后路分块对齐 normalized residual | 0.1119 | 0.0405 |
| 最佳桥接归一化误差和 | 0.0996 | 0.0516 |

时序策略改善局部连续性和桥接；前路分块对齐残差、相对旋转中位散布未同时改善。
时序初值没有替换任何 pose，仍保留后路长段漂移的质量报告。
完整初值及报告位于 `init_temporal200/`，比较见 `initialization_order_comparison.json`。

下游包现已接入重建的新运行和缓存返回，并提供 `scripts/export_dualfisheye.py` 补导出。
包为 `downstream/{images,masks,sparse/0,manifest.json,validation.json}`，默认复制实体文件。
逐图记录最终 COLMAP `cam_from_world`、K、camera/frame/capture/lens/view 身份。
所有媒体与五个模型二进制均有 SHA256；缓存绑定完整模型，验证包含尺寸、pose、K 和可搬运性。
`loma_full200_recovered_rig/downstream/` 已验证 2000 张图片、2000 张 mask、200 Frames、10 cameras、1 Rig。

BAE 的原始残差在每轮固定观测集合上、过滤前统计。原恢复初值的完整 200 帧第一轮包含
1,218,052 个观测：median 8.968 → 2.743 px，P90 27.630 → 14.186 px，mean 12.365 → 5.755 px。
这不是删点造成的误差下降；不同外轮会重三角化，不能将外轮统计当作同一观测集合。

新增 30 帧独立留出实验以随机种子 42 整条移除 20% tracks，只对剩余 61,707 点 / 185,835 观测优化。
留出的 15,426 tracks 中，8,004 条跨至少三个采集时刻，形成 15,393 个测试观测。
每条留出 track 用首末时刻的观测三角化，以中间时刻测试；同一时刻的所有镜头及虚拟视图
均在同一侧。其余 7,422 条仅跨两个时刻，不能按此协议测试，显式计数。评估不按残差删点。

| 留出指标 | 初值 | 固定共享外参 BAE | 自由共享外参 BAE |
| --- | ---: | ---: | ---: |
| median / px | 17.893 | 7.775 | 6.866 |
| P90 / px | 51.592 | 30.481 | 30.478 |
| ≤4 px 比例 | 6.51% | 27.66% | 32.30% |
| >20 px 比例 | 45.00% | 18.67% | 17.25% |
| 非有限或非正深度观测 | 408 | 162 | 189 |
| 有限观测 RMSE / px | 1075.47 | 40.35 | 143.17 |

证据支持 BAE 改善未参与优化 tracks 的典型几何一致性。自由共享外参改善 median，
但其少数极端误差、RMSE、无效深度比固定外参更差，不能声称所有指标改善。
没有外部真值或度量标定，仍不能证明全局几何及物理基线准确。
记录见 `same_observation_bae_report.json`、`bae_holdout30/heldout_report.json`；
可复现脚本为结果根目录下的 `evaluate_bae_holdout.py`，输入是首轮三角化后、BAE 前的 30 帧模型。

时序初值随后沿用同一份已验证 SIFT/LoMa 匹配图，完整执行三轮三角化和每轮 20 次 BAE。
结果为 `loma_full200_temporal_rig/`，下游包位于其 `downstream/`，对照见 `temporal_refinement_comparison.json`。

| 最终指标 | appearance + 八帧恢复 | temporal，无初值替换 |
| --- | ---: | ---: |
| 三维点 | 261,969 | 264,263 |
| 保留观测 | 722,325 | 723,348 |
| median / px | 1.3348 | 1.3543 |
| P90 / px | 3.0645 | 3.0911 |
| 每采集时刻最少观测 | 527 | 745 |
| 最大相邻步长 / 中位步长 | 5.012 | 2.465 |
| 超过六倍中位步长的边数 | 0 | 0 |
| mask 违规观测 / 非有限或非正深度 | 0 / 0 | 0 / 0 |

新结果保持 1 Rig / 10 cameras / 200 Frames / 2000 images，全量下游图片与 mask 验证通过。
时序首轮固定 1,242,049 观测上的 BAE median 8.355 → 2.768 px，P90 26.593 → 13.898 px。
两种初始化最终共享基线分别为 0.60174 和 0.71875 场景单位，说明外参仍可能依赖初值，不能宣称物理标定准确。
时序策略减少局部初始化故障和后路恢复依赖，最终像素误差略高；不是所有质量指标全面改善。
当前仅支持有序双鱼眼输入，因此默认 `sequence_order=temporal`，保留 `appearance` 对照选项。
新模块 Ruff、编译及 `git diff --check` 通过；全套 143 测试通过，默认切换后再次验证配置、初始化与导出测试。

## 2026-10-14 原始 INSV 标定提取

输入 `/kiri/insv_data/VID_20260722_152509_00_004.insv`（约 2.69 GB）保持不变。
通过 72 字节 footer 和 6 字节反向记录描述读取 1664 字节 protobuf metadata；
新增独立 `scripts/extract_insv_calibration.py`，支持有界尾部读取、可选索引、V1/V2/V3 标定解析，
保留模型和像素域，不将厂商参数伪装成现有 pipeline 的 `calibration_json`。
解析依据 telemetry-parser revision `54c85e861641f957803ca91c1961d22e3f045137`，来源写入报告。

设备字段为 Insta360 OneRS；V2/V3 的 offset 与 original_offset 各自完全相同。
V3 是 Mei/unified-sphere 加 Brown 五项畸变，双镜头并排标定域为 6272×3072，
单镜头域为 3136×3072。第二镜头 `cx` 先减 3136，得到本地图像域。

| V3 参数，单镜头标定域 | metadata lens 0 | metadata lens 1 |
| --- | ---: | ---: |
| xi | 2.014930 | 2.014930 |
| fx / fy | 2988.220 / 2987.890 | 2993.030 / 2992.640 |
| cx / cy | 1567.110 / 1529.350 | 1565.940 / 1532.040 |
| k1 / k2 / k3 | 0.23435047 / -0.30983615 / -0.88273162 | 0.23814762 / -0.30738661 / -0.94659877 |
| p1 / p2 | 0.00081769 / -0.00068621 | -0.00025536 / -0.00057454 |

按该逆向实现的单位约定，V3 原点距离为约 39.948 mm，V2 为约 40.073 mm；
这提供硬件基线候选，但尚未完成厂商到 FFBA 的坐标转换验证，不能直接写入任意尺度模型。

ffprobe 显示本文件只有一路 2944×2880 H264 视频，约 356.76 秒；metadata 仍记录两镜头标定。
原始首帧直接缩放到 1920²并半转后，与 `camera1/frame_000000.jpg` 对应：
512²诊断图相关系数 0.999939，819 个 SIFT 匹配中 814 个内点，估计 affine 几乎为单位阵。
这确认视频流与前路测试图的图像处理，不单独证明厂商 lens index 的语义或 factory 域到编码域的像素变换。
另一路视频未提供，本轮不把 metadata lens 1 与 camera2 的像素旋转绑定声明为已验证。

假设 factory 单镜头域经像素中心保持的缩放再半转，camera1 的 Mei 工作参数为
fx/fy 1829.52245 / 1867.43125，cx/cy 959.738776 / 963.34375，xi 2.014930；半转后 p1/p2 符号反转。
采样射线拟合现有角度多项式，camera1 得到 fx/fy 606.85768 / 619.43213，
k = [0.0244660604, -0.00832662478, -0.00329493487, 0.000454639514]。
在 0–100° 范围，径向函数近似最大差异小于 0.006 源像素；缺失切向项导致
完整 Mei/Brown 数学映射与现有近似的最大差异约 1.699 / 0.995 源像素（两镜头）。单调性通过。
默认等距模型与 Mei 的数学映射差异中位数约 35 源像素，不能解释为实际真值误差或重建提升。

真实 camera1 首帧五视图对比已生成并检查，Mei 与近似投影基本一致。
原始提取、流关联、数值拟合与预览文件均在 `/kiri/tmp/ffba_dualfish/insv_metadata/`。
主报告 `insv_calibration.json` 不应用图像半转；应用该变换的临时实验另见 `mei_1920_and_approximation.json`。
本轮没有替换现有粗投影或重跑重建。后续需核对另一镜头、像素域和外参坐标，
再决定采用精确 Mei 或角度多项式近似，并执行完整重投影/重建 A/B。

INSV 解析的 25 项针对性测试和 Ruff 通过；完整测试为 168 passed，编译及 `git diff --check` 通过。

## 2026-10-14：精确 INSV 投影与可优化源内参

源投影新增 `mei_brown_v3`（xi + Brown 五项）和 `mei_radtan_pro_v6`（xi + RadtanPro 十三项），
分别保持 V3/V6 的原始模型。统一使用可逆单分支检查、畸变逆解和完整有效域 mask。
不把这些参数解释成 `OPENCV_FISHEYE`；COLMAP/BAE 依旧处理十个固定 K 的 `SIMPLE_PINHOLE` 虚拟 sensor。

厂商几何源码使用连续角点坐标，数组使用整数像素中心。裁切、缩放后，
`cx_work = (cx_vendor - crop_left) * scale_x - 0.5`，cy 类同。
180° 图像半转另外变换主点和非径向项。先前近似原型的整数中心假设已更正；不会沿用其旧主点数值。
OneRS 的 camera1 图片与视频 stream0 缩放后半转对应已由像素差与匹配证明；factory lens0 的关联仍含文件命名先验，
camera2 来自另一镜头的关联没有独立伴随视频证明，结果需保留这一限制。

第二份 `VID_20260913_175229_00_006.insv` 设备字段为 Insta360 X6，含两路 1920² HEVC、1227 同步帧。
V6 标定域每镜头 7744²，metadata 指明裁到 7680²，因此先中心裁掉每边32像素再缩至1920²。
stream_type=4 和原始跨镜头静态特征支持 stream0→lens1 / stream1→lens0，两路图片均不半转。
同一批1048个未几何筛选的 SIFT ratio 匹配，反向绑定+中心裁切的旋转射线差中位数0.572°，
反向绑定直接缩放为2.324°；这用于核对像素域，不能替代完整重建质量评价。

对照数据为原200个capture与新文件均匀抽取的96个capture，分别生成2000/960张十视图工作图。
粗投影/INSV 使用同一份源像素人物 mask、工作 K、预算与匹配拓扑；固定特征源像素后再分别计算工作像素。
公共有效域与 mask 限制同时施加于两分支，清除旧坐标 E/F/H 与 pair pose；数据库仅用于已注册 pose 三角化。
初始化分别运行两路时序 Pi3X（120/5/280）与3个桥接批次（8锚点/front pose conditioning）。
完整重建均3轮×20iter；最终过滤后像素误差只作覆盖诊断。

独立评估从首轮 pre-BA tracks 随机冻结20k点，按整条track分16k训练/4k留出。
删掉 seed 全部点，只由训练tracks建点和做20iter BAE；留出track从首末capture重三角化，预测其他capture，
在同一原始源图像像素中比较各模型，所有不可投影观测记失败，不按 residual 筛选。
最终全量模型可以包含这些tracks，因此独立评估单独保存训练模型，不能混称最终模型独立留出。

源内参外循环从 INSV 的训练模型开始，仅优化每个镜头共享的 fx/fy（log参数、Huber、初值比例[0.7,1.3]），
暂固定 xi/主点/畸变/点和pose。候选随后重新投影图片、mask 与特征，再做 pinhole rig BAE。
固定 INSV 与可优化版本从同一训练模型出发、额外20iter，两分支迭代数一致；留出tracks始终不参与焦距拟合或BAE。
焦距固定点拟合本身只能说明条件误差，最终是否正向需看重新投影、BAE后的独立留出与覆盖。
内参外循环复用已优化的世界三维点与pose，仅更新观测坐标并继续BAE。
另存的重新三角化诊断可能将近退化点置于负深度、显著恶化起始目标，不能据此把求解分支的大幅差异全归因于焦距微调。

本轮产物根目录为 `/kiri/tmp/ffba_dualfish/insv_ab/`，新文件抽帧和像素域诊断为
`/kiri/tmp/ffba_dualfish/insv_second/`。初值、固定源像素轨迹、公共数据库、各次训练模型和最终下游输出均分目录保存。

### 独立结果与默认策略

同粗Pi3X起点、相同训练graph、各20iter，OneRS粗投影与精确INSV的留出中位/P90为
6.962/30.674→4.686/27.453源px（3060test obs，invalid45→32）。直接INSV投影跑Pi3X为5.639/31.222；
拖尾集中Q4（520tests，P90粗30.92→INSV直接初值54.94，同粗pose+INSV为31.72），
因此不得把源投影变化与前馈初值变化混称统一收益。
X6同样对照为7.299/29.977→2.469/18.605源px（10770tests，invalid254→92），
直接INSV前馈为2.488/18.680，各lens、四timequartile和radius bins都改善。
两组共同支持精确INSV源投影的几何收益，尚无物理真值。

fx/fy候选偏离原INSV：OneRS −0.018%～−0.055%，X6 −0.002%～+0.018%。
复用已优化世界XYZ/poses后继续20iter的固定/微调对照：OneRS 5.701/31.484 vs5.714/31.447（invalid43相同），
X6 2.458/18.625 vs2.464/18.644（invalid92相同），未见额外正向收益。
公共域OneRS train同步移除2tracks/4obs，heldout零移除；另一组具体域计数见continuation报告。
重tri诊断曾显示约30%差异，但其初始mean work loss约397/370 px，远大于前次BAE结束35 px；
reuseXYZ主对照初始mean35.063/35.067、weighted MSE138.32295/138.32277，排除了这项起点不稳定性。

默认 `calibration_source: auto`，有显式INSV路径和已核对绑定才优先使用；缺失/错误/不支持模型或镜头0水平镜像byte5时回退估算。
`insv`强制模式对上述问题报错。`initialization_projection: source|estimated`允许独立选前馈warmstart；默认source继承源投影，
OneRS可显式用estimated。源fx/fy优化保留为独立CLI外循环，不自动进入run_pipeline或自动接受候选。
实验及逐项结果索引为 `insv_ab/experiment_manifest.json`，分层审计为 `insv_ab/heldout_stratification.json`。

OneRS完整同graph3×20：rough264174点/722192观测，中位1.34994/P903.078 workpx；
fixed INSV269009点/954074观测，中位0.81258/P902.26555，观测+32.1%，平均track2.734→3.547，
frame min756→830、median3426.5→4867。两branch均mask=0、negative=0、2000images/2000masks portable校验通过。
fixed INSV基线0.049997场景单位、同镜头光心差<8e-14；这些单位不能直接比较成物理米。

X6完整同graph3×20：rough107904点/415167观测、中位1.55766/P903.29703 workpx；
fixed INSV88261点/519146观测、中位0.94388/P902.58222，观测+25.0%，平均track3.848→5.882，
frame min3020→4653、median4184→5459。点数减少但tracks明显更长，不能单凭点数评价提升。
两branch mask=0、negative=0、960images/960masks portable校验通过；固定sensor误差<6e-16、共光心差<5e-15。
fixed INSV基线0.0319675场景单位。四个完整对照均exit0，汇总见 `insv_ab/reconstruction_comparison.json`。

最终验证：205项测试通过（5个上游告警），新增/改动的dualfisheye模块及脚本Ruff、编译、help和diff check通过。
真实auto模式读取两份INSV后，与实验typed source JSON逐字段一致。默认仍不自动做源焦距外循环。
OneRS source association存在前述命名先验限制，控制实验使用运输的共同匹配图，没有把旧E/F/H当作新的几何验证；
统一入口尚未以空缓存重新提取所有INSV投影的描述子并全流程复跑。

## 2026-10-14 GeoCalib center 残余畸变验证

少量原图鱼眼 SfM 尚未启动；本次验证替代的轻量候选来源为 GeoCalib。
官方 checkout `1dedb29f94fc11b896c5f572005978aeebccd67f`，使用 distorted 权重，
原始粗投影的前后各16个均匀时刻 center，共享有效f/k1、每图重力独立；不使用INSV参数。
RGB不填人物mask，valid/person mask乘到 up/latitude confidence。

当前外部实现的固定focal/shared k1更新维有错误，以独立adapter修正；free focal行为与上游一致。
320图整数主点160按align_corners=False恢复到1024整数主点513.1，COLMAP为513.6，
原上游简单缩放得到512的结果保留为未用于评分的参考。以center_shift_only对照区分移心与畸变。
原始 fields 冻结缓存，绑定输入图/mask哈希、代码revision、权重SHA和预处理配置；
Brown k1去畸变使用精确单调分支逆解，图片、mask与特征坐标一致变换。

预BA粗Pi3X seed中center>=3captures的tracks先随机冻20k(seed42)、80/20整track切分，
heldout整条排除碰到16个GeoCalib输入时刻者。各branch公共域相同、不按误差过滤、
从同一pose重新三角化train XYZ、同gauge和20iter BAE；首/末时刻三角化heldout，其他时刻测试。
评分回到固定原始鱼眼像素，避免输出缩放降低work-pixel残差造成误判。
200帧train15998/60146obs，heldout3079tracks/4947tests；96帧train15999/91184obs，heldout1583/3121tests。
所有heldout三维链接为0，四branch gauge与测试分母逐项相同。

| 数据 | baseline中位/P90/invalid | fixed focal | free focal | center shift |
| --- | --- | --- | --- | --- |
| 200 | 4.016/19.530/61 | 3.110/18.269/63 | 4.698/21.823/57 | 4.303/20.168/65 |
| 96 | 5.201/27.980/90 | 4.927/27.828/87 | 6.196/37.780/117 | 5.220/28.034/83 |

固定focal中位改善22.6%/5.3%，两lens都改善；200帧Q3/Q4尾部和有限RMSE仍有退化。
固定focal完整输出几何覆盖front/back为88.69%/85.71%、97.67%/95.65%；
自由focal为64.53%/62.95%、88.72%/87.55%，且独立精度更差，不接受自由焦距候选。
固定focal有有限几何收益和覆盖代价，仅保留可选center试验；未更新源鱼眼模型、其余8个views或默认pipeline。
未重跑校正图片的Pi3X和fresh特征匹配，本次结论限定于同初值、同特征graph的20iter对照。

每branch导出400/192张1024 center图片及mask、2sensor/1rig/200或96frames与pose manifest，
源标定仍为粗估；几何无效输出填黑，人物mask仅用于排除特征，保留有效RGB。
工具：scripts/try_geocalib_centers.py、scripts/evaluate_geocalib_centers.py；
结果：/kiri/tmp/ffba_dualfish/geocalib_center/{old200,second96}/evaluation/center_source_pixel_evaluation.json。

## 2026-10-14 五视图预测场拟合源鱼眼

实现 `source_field_calibration.py`、`calibrate_dualfisheye_fields.py` 与
`evaluate_source_calibrations.py`。外部 GeoCalib revision/权重与 center 试验一致。
每批16个均匀时刻、前后各5视图，共160张粗投影输入；center复用校验后的原始缓存，
其他视图每图 torch seed=42+原 prepared image_id，原RGB保持人物。
缓存保留原始 up/latitude/confidence；输入图、人物/有效域mask、source calibration、
权重SHA、revision和resize配置均绑定，改输入必须新目录。

固定映射 `M0(x)=project_initial(R_lens_from_view * K_net^-1 * x)`，优化变量下
`r_theta(x)=unproject_candidate(M0(x))`。时刻重力在rig中定义，镜头重力为
`g_l,t=R_lens_from_rig*g_t`，纬度预测为 `sin(latitude)=dot(r_theta,g_l,t)`。
up预测是重力切向量 `g-r*dot(r,g)` 经候选源投影Jacobian、再经 `inverse(DM0)`
投影到固定网络图像坐标后的单位方向。这里必须包含固定映射Jacobian，
不能把源像素 up 当作虚拟 pinhole up，也不能在优化中改变输入图片。
源模型允许超过90°的鱼眼射线，使用精确三次角度多项式逆解与解析投影Jacobian；
超可逆分支观测保留并产生domain残差，不通过删难点降低目标。

网络320²整数中心 K 从 COLMAP 工作K按resize缩放后减0.5主点，
对应 `input_integer=(network_integer+0.5)/scale-0.5`。
每view均匀32²采样，排除erodedmask、非有限预测与零confidence；
同镜头同capture的24源像素bin按总采样次数倒数降权，避免重叠view重复计数。
前后共享每capture重力，物理rear R取粗Pi3X初始化，固定且不来自INSV。
释放每镜头logf/k1与16时刻重力roll/pitch，共36变量；固定主点、fx/fy比例、高阶畸变和光学相对旋转。
本轮只验证这个最小源模型，不等同于恢复厂商完整Mei模型。

独立采样审计：两批20个group的SHA/输入hash均匹配，所有观测在eroded有效mask内；
实际1024粗投影双线性map与解析映射最大差0.0007001源px，逆Jac有限差分最大1.07e-9。
置信度×overlap与实际输入差<9.94e-9。
up/down未加权up误差比center大，但加权后相近；这些是粗模型/初始g的训练一致性，非网络真值精度。

最初120评估次数默认LSMR未收敛，仅归档到 `diagnostic_120/`，不用于主结果。
有限差分彩色Jac与独立centralJac相对误差1e-8～1.3e-7；紧LSMR
`atol=btol=1e-12,maxiter=180`、最大300、原始粗初值重拟合，均按ftol成本变化收敛。
old200154次、HuberSum0.716552→0.494911；second9642次、1.473561→1.002725。
参数未触边界，全部固定观测可逆；不能称gtol收敛或全局最优。
old独立continuation与正式粗初值终点f相差<0.1px，终点更紧容差再拟合f变化<0.005%。
second有5575/140252条拟合射线超过声明的100°，实际输出继续按100°与原始aperture约束mask，必须单列覆盖代价。
所有终止选择只看固定field训练目标，不读INSV或下游测试分数。

| 数据 | 粗 f（前/后） | Geo源 f（前/后） | Geo角度k1（前/后） | INSV中心角度导数fx/fy（前；后） |
| --- | --- | --- | --- | --- |
| OneRS200 | 572.958/572.958 | 665.379/679.726 | −0.041390/−0.047419 | 606.821/619.395；607.798/620.379 |
| X6 96 | 572.958/572.958 | 640.743/623.758 | −0.047289/−0.036869 | 521.189/521.189；521.095/521.095 |

不同模型原始fx/k1不能横比；中心角度导数为theta模型f、Mei的 `fx/(1+xi)`。
工厂参数在本试验仅是一个候选/条件参照，无物理真值声明。
从原始鱼眼及同一原始人物mask重新生成2000/960张10view固定1024²/110°图片；
不会在已投影pinhole上再做一次Brown去畸变。RGB保留人物，无效几何黑边由mask排除，不裁切或改变K。

独立重建验证从同一preBA粗Pi3X模型，先筛>=3captures，再seed42冻结20k轨迹、80/20整track拆分；
heldout整条排除16个Geo预测capture，三组共同域一次确定，feature source UV、pose/gauge/预算一致。
三个分支均重新三角化train、自由共享rear外参+rigposes+XYZ，K固定，各20iter/Huber4px。
heldout首末capture只作支持、中间capture测试，全部原始源px失败保留分母，不以INSV射线作真值。
导出前所有feature XY从reference source UV映射到各candidate，保留索引；
无效未链接feature置(-1,-1)，训练公共域观测随后重写正确XY；heldout前后3Dlinks为0。
每组全10view photos/masks与rig/frame sparse模型逐张检查尺寸、K、pose与checksum。
这个三capture支持样本集不同于之前INSV/center对照，不能跨表比较数字。

总索引：`/kiri/tmp/ffba_dualfish/geocalib_source/`；
拟合与数值审计：`{old200,second96}/calibration/source_field_report.json`、`solver_convergence_summary.json`；
模型比较：`intrinsics_comparison.json`、`source_projection_curves.png`、`pinhole_comparison.jpg`；
独立重建：`{old200,second96}/evaluation/source_calibration_evaluation.json`。

| 数据 | 粗 median/P90/invalid | INSV | Geo源候选 | 固定测试分母 |
| --- | --- | --- | --- | --- |
| OneRS200 | 6.839/27.372/84 | 3.156/21.089/56 | 11.190/63.476/316 | 7325 |
| X6 96 | 7.876/43.859/125 | 3.054/29.272/60 | 13.067/95.461/204 | 4059 |

公共域：old train16000/84723obs，heldout2968/15012obs，mask/domain只移除7/1obs；
new train16000/130726obs，heldout1527/7944obs，移除91/11obs，没有移除整条轨迹。
Geo两批源像素中位/P90/失效均明显退化。new失效占5.03%，含全部失败的P95为null（无穷尾部），非报告漏值。
old输出平均几何有效率粗98.743%/INSV96.915%/Geo96.662%；
new为98.743%/99.954%/99.922%，因此new退化不能用大量裁边丢失解释。
全部分支保持同测试分母、零heldout三维链接、2000/960张完整图片和mask。

仅拟合预测场不足以恢复可用于重建的源参数。公开训练FOV20–105°、roll/pitch±45°，
部分up/down初始field重力估计诱导pitch越界（old最高约68°、new约50.5°，不是姿态GT）；
公开训练生成器排除黑像素>=1%，本次侧视图原JPEG约1.26–1.36%，网络看黑边而mask在输出后才降权。
粗源重投影残余畸变一般也不是每张虚拟图中心对称Brown畸变。
固定主点、fx/fy比例和简化模型、f/k1耦合、learnedconfidence未标定及rawfield无硬几何一致性，
都可能使内参吸收偏差；没有因果消融，不能把任何一项称为确定根因。
官方网络训练已有field/geometry损失耦合，不能说两场完全独立训练。
最终总field cost降31%，但部分up/down latitude成本反升，表明共享模型在各场之间折中。
本轮参数选择只看field训练目标，此后不追加看过heldout的候选；默认不自动使用Geo源参数。

完整3轮×20iter用运输的原SIFT/LoMa匹配图接入现有三角化、rigBAE及过滤流程，
各branch重新生成原始RGB/mask并映射feature source UV；清除旧E/F/H，SIFT原DB仅提供feature来源计数。
没有fresh匹配或重新运行候选Pi3X；完整流程输出拟合误差经过过滤，不能代替上表独立质量证据。
Geo完整结果为 `{old200,second96}/rig_geocalib/`，包括PLY、全10view下游图片/mask与sparse/manifest。
完整图使用各候选有效域，所以点数不能与之前两个branch当作完全同分母比较。
全部三种标定的公平比较、模型参数、独立审计与完整输出由 `quality_summary.json` 索引。
两份完整Geo结果均3轮×20iter/exit0：old291367点/833689obs、过滤后workpx1.196/2.923；
new120708/381079、1.543/3.278。全部最终观察正深度有限、mask违规0；
同镜头虚拟光心最大差old7.85e-14/new4.49e-15。
完整下游2000/960张图及mask、10sensor/1rig/200或96frames、K/pose/hash检查通过。
独立审计 `independent_evaluation_audit.json` overall_pass=true；全部测试240 passed、5条上游warning，Ruff/compile/diffcheck通过。
