# 双鱼眼输入与 pinhole rig 重建设计

更新：2026-10-14。工作分支：`codex/dualfisheye-rig`。
本文描述当前正式入口和几何约束；已完成的 INSV、BAE、排序、自标定与 GeoCalib 对照集中保存在
[历史实验记录](../../docs/dualfisheye_experiments.md)。GeoCalib 实验实现已移除，不属于当前流程。

## 两种正式输入

| 模式 | 配置 | dataset | 源标定 |
| --- | --- | --- | --- |
| `images` | `configs/dualfisheye.yaml` | `camera1/`、`camera2/` 所在目录 | 两镜头分别共享粗估等距参数 |
| `insv` | `configs/dualfisheye_insv.yaml` | 原始 INSV 文件 | 文件内 V3/V6 镜头参数及实际视频像素域 |

`dualfisheye.input_type` 明确决定标定来源。图片模式不从旁置 INSV 或实验 JSON 自动获取内参；
INSV 模式对缺失或不支持的标定、无法核对的镜头身份报错，不静默改成粗估。
两种入口在生成同步源图片及共享标定后，使用相同十视图、mask、初始化、匹配和 rig BAE。
运行命令、环境和下游目录见 [README](../../README.md)。

### 同步图片

按两目录中的相对文件名配对；同名图片必须由用户保证来自同一时刻。
配对缺失或重复身份明确报错。当前 `/kiri/fish_data/dualfish/` 有 200 对 1920² 图片。
`num_images`、`subsample` 保留为图片模式的输入选择参数。
每路圆心为图像中心、半径为短边的一半乘 25/24，名义 FOV 200°、零初始畸变。
这些是工程初值；200° 不是测量值或统一行业标准。对 1920² 图片，名义半径为 1000 px，等距焦距约 572.958 px。

### 原始 INSV

使用 PATH 中的 `ffmpeg`、`ffprobe`，支持单文件双视频流，以及老机型 `_00_` / `_10_` 单流文件配对。
默认发现同目录伴随文件，或用 `dualfisheye.insv_companion_path` 指定另一位置；不自动解压 ZIP。
缺少另一镜头或两路无法同步时明确报错。

单文件双流依 metadata `stream_type=3/4` 绑定镜头，规范配对文件按其布局绑定。
非规范文件名或未知布局需 `dualfisheye.insv_mapping_json` 显式指定 lens 身份。
绑定依据、原文件与视频流身份、标定变换及抽帧信息写入来源记录。
直接按原始视频像素解码，禁用自动旋转；映射中的图像旋转必须为零。
此前导出图片的缩放后 180° 半转仅属于历史数据处理，不能用于本入口。

`dualfisheye.max_frame_pairs` 默认 200，正式重建配置至少为 3。
实际采集对数为 `min(两路共有同步帧数, max_frame_pairs)`，均匀覆盖共同完整时段且包含共有首末帧，
两镜头使用同一组索引。末尾数量不等时使用共有前缀，保留完整 timelines 并报告多出的尾帧；
起始时间偏移或共有帧 PTS 不同步仍拒绝，不通过错位配对修正。
INSV 模式保持 `input.num_images: -1`、`input.subsample: 1`，避免抽帧后再次截断或改变对应关系。

元数据先按每镜头标定域应用明确的中心裁切，再按原视频宽高缩放。
保留 Mei/Brown V3 或 Mei/RadtanPro V6 的真实模型，不把参数误填到 `OPENCV_FISHEYE`。
厂商连续角点坐标转换为数组整数中心：`cx = (cx_vendor - crop_left) * scale_x - 0.5`，cy 类同。
源投影的名义 FOV 和半径边界仍是配置中的有效域策略，不应当作 INSV 提供的实测视场或镜头圆半径。
镜头标定在整个序列共享；INSV 物理平移和旋转不直接注入任意尺度 rig。

## 固定投影与分辨率

每个鱼眼生成五视图，每个采集时刻共十张；正式尺寸 1024²，水平和垂直 FOV 都为 110°。

| 视图 | 镜头局部朝向 | `R_lens_from_view` |
| --- | --- | --- |
| center | 正前方 | I |
| left | 向左 45° | Ry(−45°) |
| right | 向右 45° | Ry(+45°) |
| up | 向上 45° | Rx(+45°) |
| down | 向下 45° | Rx(−45°) |

OpenCV 坐标为 X 向右、Y 向下、Z 向前；pose 组合使用表中旋转的逆。
前后视图的重叠取决于安装方向、有效视域和遮挡，不能按视图名称相反认定精确重合。

源鱼眼内参与虚拟 pinhole K 分开管理。工作 `f=W/(2*tan(55°))≈358.506 px`，
1024 的 COLMAP 主点为 (512,512)；源图采用数组整数中心，转换显式处理半像素。
Pi3X 输入整张缩至 280²，280 是 14 的整数倍，不裁切、不 padding，FOV 保持 110°。
已知 K 同步缩放并转换到 Pi3X 的像素约定；pose 不因分辨率缩放。
特征、匹配、BAE、最终导出使用正式 1024 图片，而不是放大低分辨率预测图片。

源参数影响原像素→射线→工作像素的映射。工作 K 已由投影定义，Pi3X 预测 K 不能替代源鱼眼标定。
源参数若改变，必须重新生成图片/mask、按固定源像素重映射特征，再重建；正式流程不自动交替优化源内参。

## Mask、特征与轨迹身份

圆外、不可投影区域及人物必须排除，内部有效域为 `projection_valid & ~person_mask`。
导出 mask 白色允许、黑色排除；不把暗色场景仅按颜色判断为圆外。
YOLO 检测全部人物，`ZhengPeng7/BiRefNet-portrait` 细化并扩张；源鱼眼像素统一各视图 mask。
缓存绑定源文件、标定、人物模型和配置，避免不同投影误用旧 mask。

RGB 保留有效人物图像，mask 用于 SIFT/LoMa 选点、匹配及点图对齐的有效区。
当前 Pi3X 没有空间 RGB mask 输入，不能声称人物完全不影响前馈 poses。
不扩展到补绘、天空处理或 gyro 重力摆正。

中心/侧向 SIFT 上限为 4096/2048，LoMa 为 1024/512，均可配置。
调度窗口按采集时刻，而不是展开后的十图索引。
同镜头同帧的纯旋转视图没有平移基线，track 支持需统计独立时刻与真实光心。
同 track、同镜头、同采集时刻的重复观测去重；尚不声明跨 tracks 的全局源像素去重。

## 两路初始化与桥接

前后各使用固定主干视图，默认 center，按真实采集时序连续分块运行 Pi3X，保留重复 overlap 图像。
默认 `sequence_order: temporal`，上限 120、overlap 5；外观排序仅保留为显式对照。
DINO 的匹配召回不改变图像、采集时刻、镜头或视图身份。

桥接批次包含与两路主干完全相同的锚点图和能形成静态共视链的侧向图，
默认三批、每批八个锚点，用有效静态点图与相同图像 overlap 将前后统一到同一坐标系和尺度。
同步前后图不是同一图像，不能直接当重复 overlap，也不能把两光心当成同一点来拟合 Sim3。
多个桥接结果用于可靠性检查，不平均不可靠批次；没有可靠桥接时报告初始化失败。

一条主干出现局部跳变、另一条可靠时，可用同步另一镜头恢复局部初值；不整体平均漂移轨迹。
辅助桥接 pose/depth 副本不进入最终 camera 身份或优化变量；对应正式十视图仍进入匹配和重建。
主干深度只属于实际推理视图，不能把 center depth 复制到其他方向。

## Rig、BAE 与输出

使用 world-to-camera 变换：

```text
T_view_from_world(t) = S_view_from_lens · E_lens_from_rig · T_rig_from_world(t)
```

`S` 是固定旋转、零平移；同镜头五视图共光心。
`E_front=I` 定义参考系，`E_back` 为全序列共享 SE(3)，包含旋转和平移。
前后坐标统一后，由可靠同步 poses 的相对变换初始化共享外参；旋转在 SO(3) 上处理，不逐元素平均矩阵。

PyCOLMAP 模型为一个 Rig、十个可区分的虚拟 camera/sensor，每个时刻一个 Frame、十个 images。
虚拟外参由 `S·E` 派生，不能将十个外参全部独立优化。
BAE 优化每时刻 rig pose、XYZ、可选共享后镜头六自由度；工作 K 和镜头内部旋转固定。
`bae.optimize_intrinsics` 必须为 false，源鱼眼内参不属于此优化。

Gauge 固定观测支持充分的时刻六自由度，以及另一非退化跨时刻 pose 的一个平移自由度。
不无条件锚定首帧，也不以未知前后基线定尺度；没有度量标定，输出使用场景单位。
三角化仅更新点和 tracks，检查它未改写 poses 或共享外参；BAE 后统一写回派生 sensor 变换。

统一输出 `reconstruction/downstream/{images,masks,sparse/0,manifest.json,validation.json}`。
每个最终 `image.name` 都有对应 pinhole 图片、mask 和最终 pose/K，默认复制实体文件。
逐张验证尺寸、checksum、COLMAP 身份、K、cam_from_world 和可搬运性；辅助 camera 不计入正式图像数。

历史实验已验证几何往返、mask 排除、非零基线 rig 恢复、数值 Jacobian、二进制读回与完整导出。
BAE 及 INSV 投影有独立质量证据，源焦距微调未显示稳定收益；GeoCalib 相关实验已结束并删除实现。
新输入入口的检查结果以当前测试与运行记录为准，历史 200/96 帧实验不等同于空缓存复跑新视频入口。

## 当前输入入口验收

GeoCalib 的4个模块、4个脚本及6个专用测试已移除，保留通用源标定、INSV、rig及高级外循环工具。
当前完整测试为236 passed、5条上游warning；新视频16项测试包括真实小双流/配对文件、全时段抽帧、
尾差、时间偏移拒绝、crop/K、缓存一致性和中断清理。Ruff、编译及diff检查通过。

真实X6视频1227对时刻均匀抽出200对/400张原尺寸PNG，源索引包含0/1226，所有SHA及PTS核验通过。
OneRS的 `_10_` 伴随文件从现有 `1.zip` 解到验证临时目录；00/10分别10692/10691帧，
共有10691个时刻逐帧PTS相同，抽7对索引0/1782/3563/5345/7127/8908/10690，报告多出末帧。
两份原始视频和历史产物保持不变，临时抽帧来源与校验见 `/kiri/tmp/ffba_dualfish/input_support/verification_summary.json`。

新正式run.py从空缓存处理X6的32对：自动元数据、人物mask、两路Pi3X/桥接、SIFT/LoMa、
三轮×20次BAE与下游导出全部exit0，320张图片/mask、10相机/32frames/1rig核验通过。
最终33988点/145002观测，筛选后工作px中位/P90=0.906/2.485，mask违规/非正深度为0；仅作流程验收，不是新独立质量比较。
7对跨整段40.94秒的稀疏验证曾因桥接分数0.2375被可靠性检查拒绝；保留检查，未放宽门槛。
上限配置应保留足够共视，最低数量约束不保证重建成功。
空缓存完整结果：`/kiri/tmp/ffba_dualfish/input_support/insv_pipeline_smoke32/reconstruction/downstream/`。
