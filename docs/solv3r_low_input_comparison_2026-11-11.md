# SOLV3R 复用 FFBA low 的初始 pose 对照

## 实现变化

SOLV3R 直接复用已有的 low 张量，与 DINO 使用相同像素、尺寸和顺序，不再次读图或执行独立的 resize/crop。
删除 `initialization.feedforward.solv3r.long_side`；旧覆盖文件中的该字段现在按未知字段拒绝。
输入由 `input.stage1_downscale_n` 和 `input.stage1_multiple` 控制，SOLV3R要求后者为14的倍数。

low/high 已经覆盖相同裁切视场，K 使用现有 `scale_intrinsics_with_pyramid_records` 映射。
默认配置下仅将 K 前两行放大4倍，不能再扣一次裁切偏移。诊断 manifest 的 `input_grid/depth_grid`
改为 `ffba_low`，记录 low crop、low→source 与 low→high 变换。诊断 depth/confidence 仍不进入匹配或 BA。
模型编码完成后即可释放 low 图片张量；high 工作图与后端行为不变。

## 对照条件

- 远程 `/workspace/ffba`，修改前提交 `5ed748f4556ce02d782204cba839399044958580`。
- 同一 SOLV3R fork `be27d290dce2b51826b26d9a7c50b14e43108d22`、同一权重、固定64次更新、ray-fitting pose及共享K。
- 245和529两组图片均保持全部帧；输入文件SHA256及顺序与已有基线一致。
- 原输入：完整原图，bilinear + antialias缩放至378×504。
- 新输入：已有FFBA low，Lanczos缩放并中心裁切至350×476。尺寸均为宽×高。
- 本次比较包含尺寸、裁切和重采样方式的变化，不能归因于分辨率单一因素。
- 只运行实际 Stage A，不执行匹配、三角化或 BA。
- 参考为数据目录中的 LiDAR `transforms.json`，不参与推理；未使用 `adjust_transforms.json`。
- 每套轨迹各做一次全局 Sim3 对齐；另用前100帧锚定及相对旋转复核，不做逐段配准。

## 结果

| 数据 | 输入 | 旋转差中位数 | 旋转差P90 | 中心RMSE / D | 明显异常帧 |
| --- | --- | ---: | ---: | ---: | ---: |
| 245 | 原完整图 | 4.90° | 7.30° | 2.21% | 0 |
| 245 | FFBA low | 5.89° | 9.05° | 2.93% | 0 |
| 529 | 原完整图 | 3.50° | 6.25° | 2.77% | 1 |
| 529 | FFBA low | 4.08° | 7.57° | 2.94% | 3 |

`D = 2 * P90(norm(C_ref - coordinatewise_median(C_ref)))`。
明显异常采用此前同一描述性门槛：旋转差>30°或位置差>10%D；这不是独立真值分类。

529中459帧旋转差从166.71°降至17.04°，位置差从43.83%D降至3.09%D；但出现新异常：

| 原图 | 原旋转差 → low | 原位置差/D → low |
| --- | --- | --- |
| frame_00368.jpg | 4.90° → 84.90° | 4.22% → 46.59% |
| frame_00401.jpg | 9.81° → 73.69° | 0.99% → 3.82% |
| frame_00460.jpg | 10.19° → 12.08° | 7.61% → 10.45% |

这两组单次对照显示初始pose的整体中位数/P90有一定下降；245没有明显崩溃，529的局部失败位置发生变化。
不能仅因529的最大旋转差下降，就认为整体质量提高。结果不说明新输入下最终BA模型的质量，本次没有运行BA。
代码按请求保留low复用；未为改善指标而调整默认分辨率、迭代预算或剔除图片。

## 验证与产物

- 相关配置、初始化、K映射、原图身份、depth隔离等161项测试通过。
- 全回归额外暴露旧state缺少可选`source_metadata`的报告兼容问题；改用可选读取后，相关21项测试通过。
- 按文件隔离尝试了全部62个测试文件。其余未通过项仍包括Open3D TSDF失败和原生几何/SIFT中止；不记为完整回归全绿，未修改这些测试或依赖来绕过。
- 两个真实Stage A均完成64次更新，K_high精确等于K_low前两行×4，诊断depth全为476×350 float32。
- 与旧FFBA的image-pyramid记录对照确认源文件、low/high尺寸、裁切和缩放关系不变。

远程产物（历史路径，不是程序必需输入）：

```text
/workspace/outputs/ffba_solv3r_low_245_stageA_20261111_01/
/workspace/outputs/ffba_solv3r_low_529_stageA_20261111_01/
/workspace/outputs/ffba_solv3r_low_pose_comparison_20261111/{245,529}/
/workspace/outputs/ffba_solv3r_low_validation_20261111/
```

每组对照包含 `summary.json`、`per_frame.csv` 和 `pose_comparison.png`；验证目录保留驱动脚本、测试日志及逐文件回归状态。
245基线读取旧FFBA的 `solv3r_initialization/cameras.npz`，没有读取最终BA模型；529读取此前保存的64轮前馈相机。
