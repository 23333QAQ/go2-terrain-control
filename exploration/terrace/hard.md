# 在岩面、阶梯和悬空障碍之间探索建图

[带保护的演示](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/guarded/terrace.mp4) · [交互式点云](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/guarded/index.html?raw=true) · [PLY](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/guarded/cloud.ply?raw=true) · [轨迹](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/guarded/trace.npz?raw=true) · [10 厘米栅格](../../results/yaoqi/terrace/hard/guarded/map.npz)

![场景与最终建图结果](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/hard/guarded/overview.png)

## 地形如何改变了通行条件

Miki 等人的 [ICRA 2024 论文](https://arxiv.org/html/2403.00187v1)在[图 3](https://takahiromiki.com/explainers/confined-spaces/fig/fig3-procedural_terrain_v1.jpg)展示了先按高度连接地形块、再添加悬空障碍的方法。本项目之前用 [ETH 开源生成器](https://github.com/leggedrobotics/terrain-generator/tree/7be9d9a6ebbed7dc669486426184a4694bfd0bb6) 生成了 [40 米训练图](../fig3/README.md)。本次从其中的图 0 提取阶梯、噪声岩面、悬空体各四种模板。[模板](eth_parts.py)记录原始索引，岩面缩减为 10 × 10 个高程单元。[许可文件](../../results/yaoqi/fig3/LICENSE-terrain-generator)随仓库保存。

为保留明确边界和可验证的返回路线，我们在[普通场地](README.md)的 14.4 × 10.8 米范围内手动布置、缩放这些模板。[场景代码](hazards.py)给出了每处坐标。这是本项目为 Go2 设计的布局，未复现原论文的随机地图或 ANYmal 控制网络。

- 主楼梯从每级 7.5 厘米提高到 9 厘米，踏面深 42 厘米，共 6 级。四脚在每级水平面上的接触分别记录。
- 新增 6 处起伏岩面、8 组阶梯形障碍、5 面错位挡墙和 10 组悬空结构。悬空结构包含 111 个有碰撞的实体，东侧局部最低净空 34.8 厘米，西侧返航低梁净空 35.4 厘米。[完整场景](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/hard/guarded/scene.png)保留所有遮挡。
- 横穿的搬运车是本项目额外设计的干扰。它按预设时序独立运动，默认在第 11.8 至 19.4 秒横穿上平台。车体参与碰撞和激光遮挡。避让逻辑仅读取激光的当前车辆命中格、历史回波和机身位姿，不读取车辆计划。车辆不写进静态地图。

## 控制与观测

上楼方向和中心线由任务指定。登上平台后，[规划器](navigate.py)依据已测高程、障碍和位姿选取观测目标，再按已知通路返航。提供给[底层步态](control.py)的局部高程和净空由仿真几何采样。沿用先前训练的第 360 轮权重，本轮未重新训练。控制频率 50 Hz，12 个电机在 400 Hz 下施加关节力矩。

基础让行策略根据连续两帧车辆回波中心的移动判断是否要停车。近前方的车辆引发 0.45 秒保持，后续扫描可以续期。停留的车辆以临时障碍参与规划。关闭让行时，同一辆车仍可遮挡视线并造成碰撞。

保护版根据回波中心是否向行进方向的中心线靠近，提前把速度限制到 0.24 米每秒，并将触发停车的横向距离从 0.91 米扩大至 1.18 米。它还使用策略已有的局部净空探针，为下蹲幅度设置下限，转弯时逐步解除限制。两项保护一起测试，尚不能单独归因。

[建图](lidar.py)使用 5 Hz、32 线、6 米量程的首个命中点，点云按 4 厘米体素去重。仿真真值位姿用于帧对齐，几何分组提供理想的动静、墙体、地面与悬空物标签。地图从空白开始。覆盖率分母为扣除墙体等实体占地后剩余的参考地面格，分子为其中真正测到高程的格数。它衡量地面观测，未评价全表面重建、定位漂移或实机 SLAM。

## 回放与核验

本地种子 41 的[保护版记录](../../results/yaoqi/terrace/hard/guarded.json)中，六级踏面均有四足接触。累计让行 6.12 秒，全程 85.64 秒，路径长 35.855 米，终点距起点 0.229 米。430 帧扫描留下 183,048 个静态点，覆盖率从 9.05% 增至 10,243 / 10,471 = 97.82%。[基础让行版](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/terrace.mp4)为 83.56 秒、97.83%。同样的场景[关闭避车](../../results/yaoqi/terrace/hard/ignore_traffic.json)后第 15.10 秒碰车，覆盖率停在 44.53%。

保护版视频的爬梯、停车和低梁片段使用原速，探索段使用 5.5 倍速。为看清动作，侧面镜头隐藏近侧墙或门柱，跟拍时近处悬空障碍半透明。物理碰撞和雷达保留所有几何。下载 HTML 后用浏览器打开，可拖动旋转、点击踏面编号或「查看让行」。红点的平面位置取自当前激光命中格，显示高度使用车体中心真值。

## 配对对照

先以种子 61 至 70 检查失效模式，共 50 次。微调 PPO 结合信息增益与基础让行完成 7 次返航，另有 2 次触顶、1 次碰车。关闭避车后 10 次均碰车。该批数据用于调整保护逻辑。[初次对照图](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/hard/comparison.png)和[逐次记录](../../results/yaoqi/terrace/hard/trials.csv)单独保留。

固定保护逻辑后，改用 71 至 90 的 20 组条件，每组四种方法各运行一次。只变动小块地形、碎石、破损墙顶和车辆横穿时间，建筑主体相同。各方法共用每组条件，时移范围 ±1.235 秒。每次限时 140 秒，触顶、撞墙、碰车或失稳等会提前终止。覆盖率统计全部试验，提前停止沿用最后一帧。返航要求完成探索并停在距起点 0.4 米以内。

![验证阶段的全部 80 次结果](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/hard/validation/comparison.png)

| 方法 | 60 秒平均覆盖率 | 最终平均覆盖率 | 返航 | 未返航原因 |
|---|---:|---:|---:|---|
| 信息增益 + 规则下蹲 | 88.74% | 94.92% | 18/20 | 2 次无返航路径 |
| 信息增益 + 微调 PPO 和保护 | 89.38% | 94.64% | 17/20 | 2 次无返航路径、1 次失稳 |
| 信息增益 + 微调 PPO | 85.12% | 87.39% | 15/20 | 3 次触顶、2 次碰车 |
| 最近前沿 + 微调 PPO | 74.85% | 88.29% | 16/20 | 1 次触顶、1 次撞墙、2 次碰车 |

本地 ARM64 的[逐次数据](../../results/yaoqi/terrace/hard/validation/trials.csv)和[汇总](../../results/yaoqi/terrace/hard/validation/summary.json)显示，保护版相比基础微调版最终平均覆盖率多 7.26 个百分点，成功返航的平均用时从 83.70 秒增至 87.53 秒。规则下蹲组的返航数最高。所有方法均登上六级楼梯。

Linux x86_64 另用相同权重和 20 组条件[复测 80 次](../../results/yaoqi/terrace/hard/linux/validation/trials.csv)。[复测汇总](../../results/yaoqi/terrace/hard/linux/validation/summary.json)中四组返航次数分别与本地一致，保护版平均最终覆盖率 94.82%，其中 2 次无返航路径、1 次撞墙。[保护版演示](../../results/yaoqi/terrace/hard/linux/guarded/metrics.json)用时 79.90 秒，覆盖率 97.92%。动力学接触和轨迹存在平台差异，相同种子的复测未计入独立样本数。

## 复现

环境依赖见[普通场地说明](README.md)。代码和实验表格在主分支，大文件位于 [terrace-media 分支](https://github.com/23333QAQ/go2-terrain-control/tree/terrace-media/results/yaoqi/terrace/hard)。在项目根目录运行以下命令即可重建。

```bash
D=runs/yaoqi/terrace-reproduction
python -m exploration.terrace.run --hard --guarded --out "$D/guarded"
python -m exploration.terrace.viewer --root "$D/guarded" --out "$D/guarded/index.html"
python -m exploration.terrace.movie --trace "$D/guarded/trace.npz" --out "$D/guarded"
python -m exploration.terrace.run --hard --out "$D/basic"
python -m exploration.terrace.run --hard --ignore-traffic --out "$D/blind"
python -m exploration.terrace.benchmark --hard --root "$D/first" --workers 4
python -m exploration.terrace.benchmark --validation --root "$D/validation" --workers 4
python -m exploration.terrace.hard_chart --root "$D/first" --out "$D/first/comparison.png"
python -m exploration.terrace.hard_chart --validation --root "$D/validation" --out "$D/validation/comparison.png"
python -m unittest discover -s exploration -t .
```
