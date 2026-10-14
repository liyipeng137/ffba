# FeedForwardWithBA

使用 Pi3X 前馈重建或已有相机初值，结合 SIFT、VGGSfM / LoMa 和 BAE，生成 COLMAP 稀疏重建。
正式入口是 [run.py](run.py)，算法与执行参数统一在 [config.yaml](config.yaml)。

## 运行方式

| 选择 | 配置 / CLI | 行为 |
| --- | --- | --- |
| 标准模式 | `--mode standard` | SIFT-first，固定抽稀 center，再运行 VGGSfM |
| 轻量模式 | `--mode lite` | LoMa-B，SIFT-guided 3/5/5，matching batch=2、extract batch=4、workers=4/4、CUDA cache |
| 有序输入 | `--input_order ordered` | SIFT 与 prior 允许真实时序召回，默认窗口 ±2 |
| 乱序输入 | `--input_order unordered` | 禁用 temporal pairs 和 LoMa 序号间隔偏好；VGGSfM 使用 DINO 内部调度顺序 |
| 有相机初值 | `--prior_transforms_json /path/to/transforms.json` | 导入 Nerfstudio pose / intrinsics，不运行 Pi3X、不生成初始深度 |
| 纯图片 | 省略 `--prior_transforms_json` | 当前 ShortestPath 子集划分 + Pi3X + weighted iterative Sim3 对齐 |

普通 pinhole 输入默认 `standard + ordered`，所有组合均在 Stage A 提供 DINO 相似度；有序与乱序保持相同的前馈子集划分算法。
DINO 内部调度顺序只用于 center / owner 选择，不改变图片身份、数据库 ID，也不会给乱序输入添加 temporal pairs。

有序模式使用图片路径排序，或 transforms 的 `frames` 列表顺序；该顺序需要符合实际采集时序。
输入图片需满足当前公共尺寸要求。前馈模式保留 low/high 图片金字塔；先验 pose 模式保留原图工作分辨率。
先验 pose 是优化初值，BAE 后相机仍会更新；`bae.optimize_intrinsics` 控制内参优化。

### 双鱼眼输入（实验性 lite 路径）

`codex/dualfisheye-rig` 已实现双鱼眼投影、人物 mask、两路 Pi3X、桥接初始化和 rig BAE。
输入为 `camera1/`、`camera2/` 两个目录，按相对文件名配对同步图片；缺配或重复身份会报错。
每个时刻生成十张 1024×1024 的 pinhole：前后各 center + 四个 ±45° 视图，水平/垂直 FOV 110°。

```bash
source /opt/conda/bin/activate
python run.py --config configs/dualfisheye.yaml \
  --dataset /kiri/fish_data/dualfish \
  --output_dir /kiri/tmp/ffba_dualfish/new_run
```

在已配置 Pi3X、LoMa、PyCOLMAP 4.1 和本项目 BAE 的 CUDA 环境中使用；新增 mask 依赖见
[requirements-dualfisheye.txt](requirements-dualfisheye.txt)。保持现有 torch/BAE 环境，按需安装增量依赖。
默认普通 pinhole 路径保持原有行为，双鱼眼目前支持 `lite + ordered`。

圆外与人物区域在 SIFT/LoMa 选点时排除。人物检测覆盖全部人物，使用 YOLO 检测和固定 revision 的
`ZhengPeng7/BiRefNet-portrait` 细化，再通过源鱼眼像素统一各投影视图的 mask。
中心/侧向视图的 SIFT 上限分别为 2048/1024，LoMa 为 1024/512；预算在 `dualfisheye` 配置中修改。
时序召回按采集时刻计算；同镜头同帧的纯旋转视图不构成三角化基线。

前后主干分别运行 Pi3X，少量桥接批次用重复锚点图片的有效静态点图统一坐标系。
双鱼眼主干默认 `dualfisheye.sequence_order: temporal`：按采集时序连续分块，保留相邻分块的重复帧，跳过 DINO 外观排序。
`appearance` 可恢复原 DINO 排序和 `initialization.feedforward.splitting_type` 分块。
此选择只影响两路前馈初始化；DINO 匹配召回仍保留。独立初始化脚本使用 `--sequence_order temporal|appearance`。
辅助桥接预测不进入最终模型；桥接中出现的正式侧向图片仍属于每时刻的十视图。
一条主干出现明显局部跳变而另一路连续时，可用同步另一路 pose 恢复初值；不会整段平均漂移轨迹。
最终 PyCOLMAP 模型包含一个 Rig、十个虚拟 camera/sensor、每个采集时刻一个 Frame。
BAE 优化每时刻 rig pose、三维点和一份共享后镜头 SE(3)，同镜头五视图始终共光心且固定相对旋转。
工作 K 由投影固定，因此需 `bae.optimize_intrinsics: false`。

最终输出会自动生成 `downstream/` 下游数据包：`images/` 包含与最终 COLMAP `image.name` 一一对应的十视图
pinhole 原图，`masks/` 包含对应有效区域，`sparse/0/` 保存最终 COLMAP 相机、pose、rig/frame 和三维点。
默认实体复制图片与 mask，整个目录可独立搬运。`manifest.json` 逐图记录采集时刻、镜头、视图、camera/frame ID、
K 和 COLMAP `cam_from_world`（x 向右、y 向下、z 向前）；`validation.json` 记录所有图片、mask、尺寸及模型校验结果。
已有分阶段结果也可补导出，不需要重新运行前馈或 BAE：

```bash
python scripts/export_dualfisheye.py \
  --model_dir /kiri/tmp/ffba_dualfish/loma_full200_recovered_rig/sparse \
  --prepared_dir /kiri/tmp/ffba_dualfish/prepared_1024 \
  --output_dir /kiri/tmp/ffba_dualfish/loma_full200_recovered_rig/downstream
```

未知源内参先使用共享的等距投影初值：名义 FOV 200°、圆心在图像中心、半径为短边的一半乘 25/24。
这些是初值，不是测量标定；可通过 `dualfisheye.calibration_json` 提供两镜头的共享标定。
可选自标定脚本 `scripts/calibrate_dualfisheye.py` 使用已有静态 tracks 提议焦距，默认固定畸变和主点。
`--refine_distortion` 开放四个畸变系数；外圈非单调的候选会被拒绝。标定拟合误差下降不代表质量 A/B 已通过，候选不会自动替换投影。
前后基线使用场景单位，未做度量标定。

若保留原始 INSV，可先提取文件记录的镜头标定：

```bash
python scripts/extract_insv_calibration.py /path/to/video.insv \
  --output_dir /path/to/insv_metadata --working_size 1920
```

该工具只读取小段文件尾部 metadata，不解码完整视频，不改写 INSV，也不依赖 protobuf。
输出保留原始 offset、镜头模型和标定像素域；`--working_size` 仅给出未经裁切、旋转与像素约定验证的条件性缩放。
支持 V3 的 Mei/Brown 五参数畸变和 V6 的 Mei/RadtanPro 十三参数畸变；两者均保留精确源模型，
不把厂商参数填进 `OPENCV_FISHEYE`。工作图像、特征、rig 和 BAE 仍使用 pinhole。
源标定 JSON 通过 `model: mei_brown_v3` 或 `model: mei_radtan_pro_v6` 声明模型。

采用 INSV 时必须同时声明两路图片与 metadata 镜头的绑定、源像素约定以及图片半转。
转换会先应用标定域的中心裁切，再按实际图像尺寸缩放；厂商连续像素坐标转成数组整数中心坐标。
这些转换由数据导出方式决定，不能根据标定拟合误差自动猜测。

```yaml
dualfisheye:
  calibration_source: insv   # estimated / insv / auto
  insv_path: /path/to/video.insv
  insv_mapping_json: /path/to/mapping.json
```

`mapping.json` 示例（镜头编号和半转必须按实际导出验证）：

```json
{
  "pixel_convention": "continuous_corners",
  "cameras": {
    "camera1": {"lens_index": 0, "rotation_degrees": 180},
    "camera2": {"lens_index": 1, "rotation_degrees": 0}
  }
}
```

`insv` 模式缺失绑定、遇到不支持的模型或水平镜像标志会报错；默认 `auto` 在有明确 INSV 路径和已验证绑定时优先使用 INSV，
缺失或不兼容时回退到估算，并在 `calibration_source.json` 记录原因。显式 `calibration_json` 优先。
INSV 的物理基线和旋转没有直接应用到任意尺度的重建。

`dualfisheye.initialization_projection: source` 默认将选择的源投影同时用于 Pi3X。
设为 `estimated` 可用粗投影供 Pi3X 初始化，特征匹配、rig BAE 和最终图片仍采用所选 INSV/JSON 标定。
这两套投影具有相同工作 K、视图朝向和图片身份，共用原始人物 mask；初始 pose 只是后续优化的起点。
该选项显式配置，流程不会按留出结果自动挑初值。

INSV 源内参可以作为优化初值。源内参改变后必须重新生成十视图和 mask、把特征按原始源像素重映射，
再执行 pinhole rig BAE；只优化工作图像的 K 不能代替这一步。
对比实验复用同一份原始人物 mask，固定特征身份和公共匹配图，并在未进入 BAE 的整条 tracks 上评估源像素误差。
`scripts/refine_dualfisheye_intrinsics.py` 实现一次 CPU 外循环，优化每镜头全序列共享的 `fx/fy`，
保留主点、xi 和完整畸变，输出候选及偏离初值的比例。可指定明确的训练/留出 tracks，留出不参与焦距拟合。
`scripts/prepare_dualfisheye.py --calibration_json ... --source_mask_prepared_dir ...` 用候选重投影并复用原始人物 mask；
`scripts/remap_dualfisheye_matches.py` 生成公共有效域中的源/候选两份数据库，保持特征身份和匹配拓扑，清除旧坐标系的 E/F/H。
这份运输的匹配图用于已注册 pose 的三角化对照，没有重新验证候选图片的描述子匹配。
最后重新执行 rig BAE 和下游导出，使用 `scripts/evaluate_dualfisheye.py` 比较固定源像素的留出误差。
内参外循环的独立对照需使用 train-only 模型和 `--reuse-seed-points`，保留已优化的世界点与 pose，只重映射观测坐标。
整条 heldout tracks 不进入此前或此次 BAE；其首末 capture 提供三角化支持，其他 capture 才用于预测测试。

两份真实 INSV 对照（各冻结20k tracks，16k训练/4k留出、同初始pose和20iter）：

| 数据 | 估算投影中位数 / P90 | INSV 投影中位数 / P90 | 测试观测 / 无效观测（估算→INSV） |
| --- | --- | --- | --- |
| OneRS，200capture | 6.962 / 30.674 px | 4.686 / 27.453 px | 3060 / 45→32 |
| X6，96capture | 7.299 / 29.977 px | 2.469 / 18.605 px | 10770 / 254→92 |

这里是同一原始1920²鱼眼图像中的像素误差，全部失败观测保留在分母中，不是最终筛选后的 pinhole 拟合误差。
直接在 INSV 投影图上跑 Pi3X：OneRS 为5.639 /31.222 px，X6为2.488 /18.680 px，说明前馈初值可能改变最终结果；
OneRS 可明确选择 `initialization_projection: estimated` 保留粗投影初值。
两份源焦距拟合的偏离均小于0.06%，单独拟合的收益很小；source fx/fy 外循环是显式实验工具，主入口不会自动交替优化源内参。
复用同一train-only三维点/pose继续20iter，OneRS固定/微调为5.701/31.484与5.714/31.447 px，
X6为2.458/18.625与2.464/18.644 px（中位数/P90）。未证实额外正向收益，因此保留优化能力，默认不自动采用候选。
未经物理真值验证，以上只能证明固定源观测的几何一致性改善。

可选的 GeoCalib center 试验使用每路 16 张粗投影图片，前后分别共享一个 `simple_radial` 模型，
人物和无效区域通过 Perspective Field 的 confidence 排除，RGB 保留。
不使用 INSV 参数；GeoCalib 权重和代码作为独立外部依赖，不进入默认流程。

```bash
python scripts/try_geocalib_centers.py \
  --prepared-dir /path/to/estimated_prepared \
  --output-dir /path/to/geocalib_calibration \
  --geocalib-repo /path/to/GeoCalib --num-captures 16

python scripts/evaluate_geocalib_centers.py \
  --calibration-json /path/to/geocalib_calibration/free_focal/shared_calibration.json \
  --calibration-json /path/to/geocalib_calibration/fixed_focal/shared_calibration.json \
  --prepared-dir /path/to/estimated_prepared \
  --seed-model /path/to/pre_ba/triangulated_1 \
  --output-dir /path/to/geocalib_evaluation
```

候选使用精确 Brown 逆映射生成固定 1024²/110° 图片，同步更新 mask 和特征坐标。
GeoCalib 的整数像素主点按真实 resize 的半像素规则恢复到原图，再转换到 COLMAP 坐标；
适配层修正上游固定焦距时共享 `k1` 的参数更新索引，未修改外部源码。
每批从首次 BAE 前的 center tracks 冻结 20k，16k训练；整条留出 tracks 排除所有16个标定时刻。
四个分支使用相同粗 Pi3X poses、公共观测与 gauge、各20次BAE，
在原始鱼眼像素中预测留出 tracks 的中间时刻，失败计入分母，不按误差过滤。

| 数据 | 未校正中位数 / P90 | 固定焦距、共享 k1 | 共享焦距和 k1 | 测试观测 |
| --- | --- | --- | --- | --- |
| 200 帧 | 4.016 / 19.530 | 3.110 / 18.269 | 4.698 / 21.823 | 4947 |
| 96 帧 | 5.201 / 27.980 | 4.927 / 27.828 | 6.196 / 37.780 | 3121 |

固定焦距版中位数分别改善22.6%/5.3%，仅移心对照没有同样收益。
200帧无效预测61→63、有限误差RMSE19.14→19.92，部分时间段尾部变差；96帧无效预测90→87。
二次校正也不能补回首次投影没采样的区域：固定焦距版前/后几何覆盖为88.7%/85.7%与97.7%/95.7%；
自由焦距版覆盖更低，且两批留出误差均退化。因此保留为中心视图可选试验，不自动启用、不套用到其他八个视图。
本试验运输已有匹配图，未重跑校正图片的 Pi3X、特征提取或完整十视图流水线。
每分支 `downstream/` 已输出两路 center 图片、mask、对应两相机 rig/frame sparse 模型与 `pose_manifest.json`。
结果索引为 `/kiri/tmp/ffba_dualfish/geocalib_center/quality_summary.json`。

五视图源标定试验直接优化原始鱼眼模型，前后各共享焦距尺度和角度多项式 `k1`，
每个选定时刻共享一个 rig 重力方向。主点、fx/fy 比例、高阶畸变和物理镜头旋转保持固定；
旋转取粗 Pi3X 初始化，不使用厂商旋转或 INSV 内参。
每路16个时刻的五视图缓存原始 up/latitude/confidence，固定粗投影的源像素映射及其 Jacobian。
候选射线在该固定映射中解释预测场，重叠源区域降权；优化不反复生成图片或调用网络。
此复合模型可处理源鱼眼超过90°的射线，不能直接用 GeoCalib 的 perspective 相机替代。

```bash
python scripts/calibrate_dualfisheye_fields.py \
  --prepared-dir /path/to/estimated_prepared \
  --rough-initialization /path/to/initialization/rig_initialization.npz \
  --output-dir /path/to/source_field_calibration \
  --geocalib-repo /path/to/GeoCalib --num-captures 16

python scripts/prepare_dualfisheye.py \
  --dataset /path/to/dualfish --output_dir /path/to/candidate_prepared \
  --calibration_json /path/to/source_field_calibration/candidate_calibration.json \
  --source_mask_prepared_dir /path/to/estimated_prepared --size 1024

python scripts/evaluate_source_calibrations.py \
  --reference-model /path/to/pre_ba/triangulated_1 \
  --reference-prepared /path/to/estimated_prepared \
  --candidate coarse:/path/to/pre_ba/triangulated_1:/path/to/estimated_prepared \
  --candidate insv:/path/to/pre_ba/triangulated_1:/path/to/insv_prepared \
  --candidate geocalib:/path/to/pre_ba/triangulated_1:/path/to/candidate_prepared \
  --calibration-captures-json /path/to/source_field_calibration/protocol.json \
  --output /path/to/three_way_evaluation --bae-iterations 20
```

`--mode predict|fit` 可拆分 GPU 字段预测和 CPU 拟合；已有 center 字段可用
`--center-field-cache-dir` 校验后复用。缓存绑定图片、mask、模型权重与代码版本，
保留原始预测、固定源像素及逆映射 Jacobian。拟合采用紧 LSMR 和最多300次 evaluations，
完整数值终止条件写入报告，达到预算上限不代表收敛。
拟合后从原始鱼眼重新生成全部十张 1024²/110° pinhole 与 mask，不做第二次 pinhole 去畸变。
图片保留人物；mask 排除人物、圆外和不可逆投影区域。工作 K 固定，BAE 优化 rig poses、XYZ 和共享后镜头外参。

三组独立评估先选至少三个 capture 的 pre-BA tracks，再冻结20k并按整条track划分训练/留出；
留出轨迹整条排除16个预测时刻。三组从相同粗 poses 重建训练点，使用共同源像素观测域与20iter BAE，
首末 capture 三角化、其他 capture 测试；失效预测计入分母。每组 `downstream/` 包含全部十视图、
mask、COLMAP sparse rig/frame 模型及 `manifest.json`，导出逐张验证尺寸、checksum、K 和 pose。
此样本集不同于前面的 INSV 与 center 对照，只能在本组三个分支内比较。

两批试验均未证实五视图 field 源标定的正向收益。下表为独立测试的原始鱼眼像素中位数 / P90，
每组分母分别固定为7325/4059个测试观测，失效也计入分母：

| 数据 | 粗标定 | INSV | GeoCalib 源候选 | 失效数（粗 / INSV / Geo） |
| --- | --- | --- | --- | --- |
| OneRS，200capture | 6.839 / 27.372 | 3.156 / 21.089 | 11.190 / 63.476 | 84 / 56 / 316 |
| X6，96capture | 7.876 / 43.859 | 3.054 / 29.272 | 13.067 / 95.461 | 125 / 60 / 204 |

预测场训练成本两批约下降31%，但重建留出误差都上升，不能以预测场拟合代替重建质量判断。
本轮仅释放源焦距和低阶畸变，主点/纵横比例固定，模型不同于厂商完整 Mei。
110°及部分up/down姿态超出公开训练范围、侧视图黑边和共享场之间不一致可能使拟合吸收网络偏差；
这些是待验证原因，不是已证实根因。
保留此方案为显式试验，默认仍采用已核对的 INSV 或粗估，不自动采用 Geo 候选。
三种源模型的主点、中心角度导数（theta模型f、Mei的fx/(1+xi)）、射线曲线和覆盖率保存在
`/kiri/tmp/ffba_dualfish/geocalib_source/intrinsics_comparison.json`；不要直接横比不同模型的原始fx/k1。
独立质量总索引为 `/kiri/tmp/ffba_dualfish/geocalib_source/quality_summary.json`。
两个 Geo 候选也跑通现有完整3轮×20iter重建并导出全10view：
OneRS291367点/833689观测，X6 120708点/381079观测，最终mask违规和非正深度均为0。
筛选后工作px中位/P90为1.196/2.923与1.543/3.278；这些是已筛选的训练拟合误差，
不能覆盖上表固定测试集合的退化。完整输出在 `geocalib_source/{old200,second96}/rig_geocalib/downstream/`。
本次复用并运输已有特征匹配图，未重新跑候选图像的 Pi3X、特征提取或匹配。

OneRS完整3轮×20iter同匹配图：粗投影264174点/722192观测、最终工作px中位1.350/P90 3.078；
INSV269009点/954074观测、中位0.813/P90 2.266，平均track长度2.734→3.547，最弱frame观测756→830。
两者mask内观测和负深度均0，2000张图像/2000份mask及最终pose均已导出并校验。
这些过滤后指标只补充覆盖/稳定性证据，正向判断仍以同源观测的独立留出为依据。
X6完整同graph3轮×20iter：粗投影107904点/415167观测、中位1.558/P90 3.297 workpx；
INSV88261点/519146观测、中位0.944/P90 2.582，平均track长度3.848→5.882，最弱frame观测3020→4653。
点数减少但观测与跨帧连接增加，不能仅根据点数判断质量。两者mask内观测/负深度均0，960图像/960mask的独立数据包校验通过。

完整测试集已通过分阶段脚本运行：200 个 Frame / 2000 张工作图像。时序初始化无需同步后路替换初值，
最终约 26.4 万点、72.3 万观测，重投影中位数 1.35 px / P90 3.09 px，mask 区域观测为零，时间步长无六倍中位数以上的跳变。
原外观排序加八帧局部恢复的对照为 1.33 px / P90 3.06 px；时序改善初始化连续性，最终像素误差相近。
两次完整重建沿用同一份匹配图；统一入口尚未从空缓存完整复跑。此前 BAE 的同观测误差和独立留出 tracks 均有改善，
共享外参自由优化的旧留出极端尾部仍比固定外参差；该旧测试使用外观排序，不能当作当前时序/INSV对照。
精确 INSV 的投影对照见上表，VGGSfM rig 适配仍为后续工作。
详细设计、试验目录和验收记录见 [双鱼眼 rig 设计](.ai/plan/dualfisheye_rig_design.md)。

### 轻量模式 CLI（云端 789_room）

在已配置的 Ubuntu / RTX 4090 环境中，从当前整理分支运行：

```bash
source /opt/conda/bin/activate && conda activate gluemap-merg3r
cd /kiri/FeedForwardWithBA
set -o pipefail
mkdir -p /kiri/tmp/ffba_789_lite_cleanup

python -u run.py \
  --config config.yaml \
  --dataset /kiri/codex_use_data/789_room/image \
  --prior_transforms_json /kiri/codex_use_data/789_room/transforms.json \
  --output_dir /kiri/tmp/ffba_789_lite_cleanup \
  --input_order ordered \
  --mode lite \
  2>&1 | tee /kiri/tmp/ffba_789_lite_cleanup/run.log
```

其他数据请修改输入、先验和输出路径；每次实验使用独立输出目录。
纯图片标准模式：

```bash
python -u run.py \
  --dataset /path/to/images \
  --output_dir /path/to/output \
  --input_order ordered \
  --mode standard
```

## 配置

CLI 仅保留 `--config`、`--dataset`、`--output_dir`、`--prior_transforms_json`、`--input_order`、`--mode`。
旧的 `--ba_backend`、`--vggsfm_schedule_mode`、`--loma_match_batch_size` 等参数已移除；请在 YAML 中配置。

可以直接编辑 `config.yaml`，也可以通过 `--config experiment.yaml` 提供部分覆盖。
优先级为仓库默认配置 → 实验 YAML → CLI 的 mode / input_order。
未知字段、重复键、错误类型和非法范围会在模型加载前报错。

```yaml
# experiment.yaml：只覆盖以下值，其余继承 config.yaml。
prior:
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
| `pipeline` | standard/lite、ordered/unordered |
| `input` | 图片采样、low/high 分辨率 |
| `retrieval` | DINO 相似度混合；long_side/batch_size 保留先验 pose 路径的预处理设置，前馈路径仍复用 low images |
| `initialization.feedforward` | 内参估计、子集大小、重叠和现有划分设置 |
| `sift` | pose 邻居、旋转阈值、时序窗口、强边的内点和覆盖判据 |
| `prior.vggsfm` | group 策略、center gap、query、阈值、batch、权重路径 |
| `prior.loma` | DINO top-k、3/5/5、batch、workers、cache |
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

### 共同后端与轻量约定

唯一 BA 后端是 BAE，只处理真实 tracks；正式流程已去掉 Ceres BA 和 virtual-track 构建。
仍使用 PyCOLMAP/GlueMap 的匹配、几何验证、三角化、SelectTrack 和模型读写。

- 三角化固定 `ignore_two_view_tracks=True`，不保证后续过滤后的所有 track 均有至少 3 个观测。
- SIFT 和 prior 全部参与 SelectTrack，支持阈值默认 512；“共同筛选”不是保留全部 tracks。
- 默认三轮 refinement，每轮 BAE 优化 20 次；仅最终轮执行原有逐级 post-BA filter。
- 默认优化内参，Huber delta 为 1，最终轮为 2；前置 angular filter 为 1°。
- 轻量模式不设置 observation cap，`bae.max_observations` 必须 ≤0；标准模式默认也关闭预算，可按需要配置。
- LoMa 内部 PyTorch CPU 线程固定 8，退出 prior 阶段时恢复原值。CPU/CUDA cache 均为进程内缓存，在进入 BAE 前释放。
- LoMa pair 池为 pose ∪ DINO top-30 ∪ temporal（仅有序）；保留 temporal，每图对其余 sufficient/insufficient/untried 候选最多选 3/5/5，任一方向选中即执行。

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
  config.py                 # YAML / CLI / 校验 / 生效配置
  pipeline.py               # 主流程调度
  refinement.py             # Stage B：连接匹配与重建
  types.py                  # Stage A 状态
  refinement_config.py      # 后端配置适配（默认值来自同一 YAML）
  initialization/           # 图片、DINO、Pi3X、pose 导入、划分、Sim3 对齐
  matching/                 # SIFT、center 调度、group、VGGSfM、LoMa
  reconstruction/           # 数据库、三角化、SelectTrack、过滤、BAE
  reporting/                # 统计、深度导出、group 可视化
```

旧 `algos/` 暂时保留，正式管道不再导入它。旧 `utils` 路径仅保留少量转发，避免历史分析脚本复制实现。
[旧流程与实验 CLI](docs/legacy_pipeline.md) 仅供历史对照，不能直接用于新入口。
设计和验证记录见 [整理方案](.ai/plan/pipeline_cleanup_design.md)。

## 环境与验证

复用已有 `gluemap-merg3r` GPU 环境。新配置加载需要 `PyYAML`；LoMa 的依赖见
[third_party/LoMa/pyproject.toml](third_party/LoMa/pyproject.toml)，首次加载按上游机制下载权重。
VGGSfM 权重位置在 `prior.vggsfm.weights` 配置；GlueMap、BAE、Pi3X 的安装需求与整理前相同。

```bash
python run.py --help
python -m pytest -q tests
```

`--help` 不加载 torch 或模型。完整测试需要 torch、pycolmap 与 pygluemap；CPU 主机可运行配置及匹配数据逻辑测试，不能替代 GPU 端到端验收。

当前整理版已通过远程 **106 项测试**及 **5 次 8 图 GPU 全流程验证**，覆盖先验/前馈、两种 prior、有序/乱序、深度 fallback 与多子集对齐。详细产物与结论边界见整理方案；尚未完成 789 图质量 A/B。
