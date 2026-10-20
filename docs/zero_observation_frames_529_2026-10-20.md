# 529 数据逐轮零观测帧删除对照

2026-10-20，基于 main `a6d7eff` 加本次实现。在这组数据上，逐轮删除零3D观测帧未显示整体质量下降；少量自拟合指标改善与重复求解波动接近，不能证明位姿或绝对几何精度提升。部分局部位姿和点云尾部仍有变化。开关默认关闭。

## 实现和执行位置

```yaml
refinement:
  drop_zero_observation_frames: true
```

普通图片每轮执行：三角化 → SelectTrack → 原有观测过滤 → BAE20（最后一轮含原有post-BA观测清理）→ 删除零3D观测的image/frame → 下一轮seed。仍有1条观测的帧保留，不使用此前匹配准入的10观测阈值。

删除前检查Point3D track和Point2D的双向链接。删除更新注册状态并物理移除image/frame，保留共享camera/rig和所有其他ID、K、pose、XYZ、track及观测索引。多图共享frame遇到删除候选时，在任何变更前报错；全部注册帧被删时明确终止。双鱼眼适配器不使用这个开关。

最终1°三角化角复检及10D裁切仍仅在所有refinement后执行。严格按本次实验范围，不在最终点过滤后追加删帧，因此其他数据仍可能在最终删点后再次产生零观测帧。

每轮报告在`refine_stats.json`的`augmented_refinement.iterations[].zero_observation_frame_filter`，汇总在`augmented_refinement.zero_observation_frame_filter`，含图片名、原ID和删除轮次。pipeline汇总使用最终实际注册帧数，并累计初始准入及post-BA删除数；原始工作图和特征数组保留原索引供名称关联。

## 对照条件

- 数据：`/kiri/img_data/529_img/image`；复用`/kiri/tmp/ffba_pinhole_depth/529_sift_loma_20261020/529_n4`的coarse、NPZ内参和SIFT+LoMa合并数据库，没有重跑或改变初始化、匹配、人物／天空mask。
- 普通工作图1400×1904，前馈来自原n=4运行；双鱼眼`pinhole_size: 1024`不参与普通工作尺寸计算，未修改。
- 三轮BAE，每轮20次，matrix-free、优化共享SIMPLE_PINHOLE内参、Huber为1/1/2，观测预算关闭，最终1°/10D不变。本次没有继续depth、TSDF或LingBot。
- 顺序运行baseline、drop、baseline_repeat；实际refinement参数仅drop开关一项不同。实验统一Python/NumPy/Torch及native三角化seed=0；生产三角化默认seed=-1未改。固定seed不保证GPU求解逐位确定。
- 冻结并复核输入、186个仓库实现文件及实际BAE路径下19个Python文件。各组使用逻辑一致的独立数据库副本；原结果不覆盖。SIFT特征按图片名加载，保留529个原始槽位，删除后不压缩或重编号。

## 输出和恢复机会

| 指标 | baseline：关闭 | drop：开启 | baseline_repeat：关闭重复 |
| --- | ---: | ---: | ---: |
| 注册帧 | 529 | 521 | 529 |
| 有3D观测的帧 | 521 | 521 | 522 |
| 零3D观测帧 | 8 | 0 | 7 |
| 3D点 | 118,024 | 117,747 | 116,518 |
| 观测 | 644,959 | 645,016 | 645,933 |

drop三轮分别删除7、1、0帧。首轮为`frame_000036.png`、`037`、`367`、`390`、`392`、`411`、`458`；第二轮为`frame_000324.png`。这些均为工作图编号，完整名称和原image/frame ID见删除报告。

前7帧在两组关闭运行中都未恢复任何3D观测。324在两组关闭运行首轮均有1条观测，第二轮均降为0；baseline后续未恢复，baseline_repeat第三轮及final恢复2条观测，对应两个不同3D点，各自最终只与另一张图片组成两视图track。不能称永久删除完全没有恢复损失；本次损失仅涉及一个极弱支持帧，符合此次实验希望舍弃此类帧的取舍。

drop相对baseline少277点（0.235%）、多57条观测（0.009%）。点数差小于两次关闭运行自身的1,506点差；数量本身不能判断几何正确性。

## 相同样本上的一致性和位姿变化

独立CPU读取最终COLMAP binary，以精确`(image.name, point2D_idx)`求三方交集。统一分母为579,067条观测，XY逐值相同，全部有限；不依赖Point3D ID、不按误差挑样本，也不去掉同帧不同keypoint的多重观测。

| 三方共同观测指标 | baseline | drop | baseline_repeat |
| --- | ---: | ---: | ---: |
| pixel中位数 | 1.718696 | 1.704513 | 1.729885 |
| pixel P90 | 7.829777 | 7.802597 | 7.865191 |
| pixel RMSE | 4.310798 | 4.294386 | 4.326757 |
| angular中位数（度） | 0.059859 | 0.059385 | 0.060270 |
| angular P90（度） | 0.269653 | 0.268509 | 0.270734 |
| angular RMSE（度） | 0.149324 | 0.148727 | 0.149897 |
| angular≤0.5°观测 | 577,206 | 577,193 | 577,204 |

drop的中位数及P90略低，但不是全部观测或尾部指标都改善；≤0.5°观测比baseline少13条。这些是参与重建的观测上的自拟合诊断，不是独立位姿真值。

统一使用全部共同521帧拟合Sim3，无异常值剔除。相对baseline，drop的相机中心变化中位数/P90为轨迹D的0.1130%/0.8958%，旋转变化为0.3040°/1.0957°；baseline_repeat分别为0.1654%/1.3247%D、0.5013°/2.4120°。这是解的差异，不能据此认定哪组位姿更准确。个别弱支持帧仍有大变化，例如drop相对baseline的457帧旋转差约24°，两组该帧仅12/25条观测。

局部点云差异也不能忽略：基线点到对齐后drop点云的最近距离P90/P95为1.6804%/3.8328%D，基线到重复关闭点云为1.4242%/2.7948%D。这些尾部分位更大；最近点距离同时受密度和覆盖影响，不是真值误差。因此不声称所有指标都落在重复波动内，也没有完成高斯或稠密重建质量验证。

## 最终裁切与求解波动

baseline/drop/repeat的最终10D分别删除27/5/25点。独立反事实在baseline几何上只去掉那8个相机中心：固定D时保留点集合不变；重算D从7.135822变为7.181722，仅额外保留2点。在drop自身几何上改用baseline的D，保留点集合不变。277点差主要不是D定义变化造成的，不能用这组裁切数量推断BA质量。

三组初始seed及首轮三角化的五个binary完全相同。首轮BA后仍是完全相同的204,017条track、467,340个观测端点，输入gauge/K/initial loss一致，但pose、XYZ和K已经出现数值差异，且发生在首次删帧之前。首轮baseline与repeat的焦距差约0.799px，而baseline与drop约0.00227px。这限制了对最终微小变化的因果归因。

零观测帧原本已不进入该轮BAE的活跃相机集合；这次策略主要得到更干净的注册模型，并阻止后续极弱恢复。在529上可以作为可选策略使用，当前证据不支持把它描述为稳定的BA质量提升。

## 测试与产物

`source /opt/conda/bin/activate`后执行`python -m pytest -q tests`：**736 passed，5条已有依赖警告，69.26秒**。新增测试覆盖0/1观测、非连续ID、共享camera、frame安全拒绝、保存重读、每轮控制顺序、禁用时恢复机会、真实PyCOLMAP连续三角化不带回删除帧，以及最终点过滤后不额外删帧。

独立验控通过：三组complete/0、参数仅一项不同、全部9个after-BA→下一轮seed/pre-final边界仅删除零观测image/frame，其他pose/K/XYZ/color/error/track/XY精确不变，累计删除帧不在后续三角化注册集合中，原输入和冻结源码SHA均未变化。

实验目录：`/kiri/tmp/ffba_pinhole_depth/zeroobs529_20261020/`。

- `baseline/final/`、`drop/final/`、`baseline_repeat/final/`：最终COLMAP模型；同组`final.ply`可预览。
- `run_replay.py`、`prepared_manifest.json`、各组`actual_refinement_args.json`、`stats.json`、`execution.json`：复放入口、输入及运行记录。
- 各组`after_ba_iter_1..3/`、`input_seed_iter_1..3/`、`pre_final_filter/`：每轮快照和独立计数。
- `verification/comparison_all3_v2.json`：完整两两比较、逐帧信息、裁切分解和恢复机会。
- `verification/comparison_uniform_521_v1.json`及样本NPZ：三方统一帧/观测分母补充。
- `verification/replay_control_audit.json`、`first_round_repeat_diagnostic.json`、`pytest.log`：机械验控、首轮数值波动和测试日志。

评分脚本及样本定义均保留SHA。最初读入器错误拒绝了同一track内同image的不同Point2D观测；v2仅放宽此不适用的断言，诊断并保留全部观测，未修改数据、误差计算或阈值。v1、失败记录和唯一兼容性diff一并保留。两组该形态分别有17,265/17,305条track，重复的完全相同`(image, Point2D_idx)`元素均为0；本次没有额外实施轨迹去重。
