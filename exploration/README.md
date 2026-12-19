# Go2 废墟楼层探索与激光建图

一层 40 × 30 m 的模拟建筑包含 13 个房间、两条横廊、两条纵向联络通道、侧门、断墙、立柱、塌方和尽头。机器人从 (2, 2) m 朝东起步，不提供房间表、障碍坐标或探索路线。不同种子改变门洞位置、宽度与障碍高度，同属一个建筑平面布局。

## 运行

在仓库根目录使用 requirements.txt 中的环境。无需 GPU 或 ROS。

```sh
python -m unittest discover -s exploration
python -m exploration.run --mode all --seeds 101 102 103 104 105 --budget 1200 --out runs/benchmark
```

每个种子和算法有独立输出目录，不覆盖已完成的实验。map.pgm 与 map.yaml 为 ROS map_server 的二维栅格格式。metrics.json 是离线评分，trace.npz 包含 5 Hz 位姿、19 维关节和基座状态、雷达量测、速度指令、目标、地图更新、覆盖率和路程。时间单位为秒，距离为米。地图原点在左下角，NumPy 行索引朝北增长，导出 PGM 时翻转行序。

## 探索闭环

1. **传感与定位**。在机身上方 15 cm 处，用 MuJoCo 多射线模拟水平稳定的 360° 二维雷达，每次发射 540 束，量程 5.5 m。只检测场景实体，墙会遮住后方。使用仿真基座位姿，实验没有估计里程计漂移，也没有实现 SLAM 回环优化。
2. **建图**。10 cm 栅格从全未知开始。射线经过的格子累积空闲证据，端点累积障碍证据，背后保持未知。显式区分未观测、空地与墙面。规划器只看到当前地图、位姿与扫描。
3. **规划**。墙体向外扩张 50 cm，未知区域留出 30 cm 缓冲。在 20 cm 网格上做四邻接广度优先搜索，得到可达性、通行代价和父节点。候选观察点位于可达安全区，邻近空地与未知区域的交界。沿可视直线简化路径，跟踪路径点，根据新扫描重新选目标。没有可达候选后尝试返回起点。无可用路径、卡住、倾覆、时间耗尽会分别记入状态，不以真值覆盖率决定何时停止。
4. **运动控制**。每 0.2 秒下发前向速度和偏航角速度，限制在 0.42 m/s 和 ±0.65 rad/s。对角小跑参考在 50 Hz 更新，单腿逆运动学、支撑力前馈与 400 Hz PD 控制实际 12 个关节。初始化之后仅施加力矩。通道地面平整，废墟作为绕行障碍。之前的直行 PPO 没有转向指令，此处使用能原地转向的独立步态控制器。

## 预先约定的对照

四组共享场景、起点、雷达、建图算法、速度上限、关节控制器和 1200 秒仿真预算。开发种子为 42、43、44。正式评估采用 101–105，以 101 做回放。报告固定 300、600、900、1200 秒的可达覆盖率、第一次达到 90% 与 95% 的时间、行程和返航状态，提前结束后保持最后一张地图。

- **reactive 局部避障**。只看当前激光扫描，直行遇阻后选择宽敞方向转弯，等价方向随机打破平局。同步建图供离线评估，控制不利用地图记忆，没有自主返航目标。
- **nearest 最近前沿**。按可通行路径找最近的候选点。使用和改进方案相同的前沿检测、路径规划、轨迹跟踪与返航逻辑。
- **utility 效用前沿**。对同一批候选和同一份预计可见未知面积 G，使用 G × exp(−0.2 D)，距离 D 的单位为米。是经典 GB-L 评分在栅格前沿上的适配，沿用 [Holz 等第 3.2 节](https://www.ais.uni-bonn.de/~holz/papers/holz_2010_isr.pdf#page=5) 的距离系数。参考 [ARiADNE 第 V 节](https://arxiv.org/pdf/2301.11575#page=5) 的对照设计。没有引入这些论文中的完整采样、熵计算或学习网络。此项为按文献补充的对照，使用已固定的 5 组试验，不调整其他算法。
- **gain 收益与代价联合选点**。每平方米保留一个代表候选，沿 96 个方向模拟扫描，预测未被已知障碍挡住的未知面积 G。按 (G + 12) / (D + 1.5 + 1.6 × (1 − cos θ))^1.7 排序，D 是通行距离，θ 是目标相对航向。常数为启发式调参值。若选中点超过 6 m 且 3.5 m 以内还有前沿，先补扫近处。

仿真结束后才读取碰撞几何做独立评分。可达覆盖率的分母是半径 0.46 m 的圆盘从起点可达的自由格数，分子为其中被正确标为空闲的格数。这衡量建图覆盖，不能解释成每格都踩过。全图已知率还包括墙内等无法直接测量的位置。边界匹配允许横纵各一格偏差。墙面与栅格对齐、理想定位和无噪声激光让该测试比实机容易。不同平台的浮点数和接触差异可能引起不同路径。

## 可参考的开源实现

- [Go2 Frontier Exploration](https://github.com/gladgaeun/go2_frontier_exploration) 展示如何将 ROS 2、Go2、前沿探索与 Nav2 组合。
- [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox) 提供二维激光扫描匹配和位姿图。
- [FAST-LIO](https://github.com/hku-mars/FAST_LIO) 提供三维激光惯性里程计，[Elevation Mapping CuPy](https://github.com/leggedrobotics/elevation_mapping_cupy) 可供研究起伏地面的高程建图。

这些项目用于技术路线调研，运行本实验无需安装它们。

## 查看与复现回放

![楼层俯视图](../results/exploration/scene.png)

[文献和四组对照](literature.md) 汇总了选择基线的依据、配对结果和局限性。下载 [index.html](../results/exploration/index.html) 到本地即可离线拖动回放。示例使用预先选定的 101 号地图，图中分数与五图均值不同。

![第 600 秒四种方法的地图与轨迹](../results/exploration/comparison.png)

完成上方五种布局的试验后，用下面的命令重新生成统计、互动页面、俯视图、对照视频和 20 秒原速运动片段。渲染需要 FFmpeg、中文字体和 MuJoCo 渲染环境。无显示器的 Linux 可在安装 OSMesa 后设置环境变量 MUJOCO_GL=osmesa。原速片段重新执行保存的速度指令并核对每次扫描时刻的机身和关节位姿，请在产生原始试验的平台执行。

```sh
python -m exploration.summarize --out runs/benchmark
python -m exploration.dashboard --out runs/benchmark --seed 101
python -m exploration.overview --out runs/benchmark --seed 101
python -m exploration.movie --out runs/benchmark --seed 101
python -m exploration.walkthrough --out runs/benchmark --seed 101
```

[示例地图](../results/exploration/101/gain/map.pgm) 和 [地图参数](../results/exploration/101/gain/map.yaml) 需放在同一目录。原始传感器记录可按以上命令在各自的实验目录重新生成。
