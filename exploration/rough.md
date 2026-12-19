# Go2 在起伏废墟中的自主探索、建图与返航

**在同一批楼层上，路线要兼顾探索效率和返航能力。** 起伏上限为 3.5 cm 时，微调 PPO 配合地形风险规划在 5 个变体上都完成了建图和返航。效用前沿更早看清楼层，平均提前 113.4 秒达到 95% 覆盖，但有一次在返航前跌倒。起伏上限为 7 cm 时，所有方法都只能在少数试验中完成任务。

[四组同步探索，40 秒](../results/exploration/rough/comparison.mp4) · [Go2 关节与足端，原速 24 秒](../results/exploration/rough/rough-risk.mp4) · [可拖动回放，下载 HTML 后本地打开](../results/exploration/rough/index.html)

![3.5 cm 地形中第 221 号场景的真实轨迹、断板与碎砖接触](../results/exploration/rough/scene.png)

## 系统如何闭环

1. **传感与地图**　40 × 30 m 楼层含 13 个房间、残墙、立柱、盲区和回廊。每张地图约 310 m² 由静态起伏构件覆盖，包含错台碎砖、断板、横梁和双向坡。所有低矮构件参与 MuJoCo 碰撞。每 0.2 s 从仿真给定的平面位姿获得 540 束水平测距，最大量程 5.5 m。10 cm 栅格从未知开始更新。低矮构件单独测高，规划器只看已测空闲区域的高程。
2. **选点与返航**　从已知空闲区和未知区的交界选候选点。原信息增益法综合可见面积、路程和转向。地形风险法进一步计算每个中心周围 7 × 7 格内的已知最大高差，除以 6 cm 后截到 0–1。四邻接图上的单位成本为 1 加 5 倍沿边风险，用 Dijkstra 同时决定选点代价与路径。路径简化要保持峰值和累计起伏代价不升高。风险值描述几何起伏。无前沿时沿已知区域回家。
3. **从速度到关节**　跟踪器输出前进速度和转向角速度，限幅 0.42 m/s 和 ±0.65 rad/s。原复杂地形策略用于直行。这里将速度、航向误差和 5 × 5 局部高程探针转到随行参考系，微调版将原横向偏差槽换为角速度指令。对角小跑的足端轨迹叠加转弯切向位移，单腿逆解产生目标角。80 维观测进入 256/128/64 隐层的 ELU 网络，输出 12 个残差。50 Hz 更新目标，400 Hz 关节 PD 带力矩限幅。浮动基座只由接触与物理积分推进。
4. **受困处理**　所有 PPO 组采用相同的显式转向、停车和脱困逻辑。两步态周期内位移不足 10.5 cm 且航向变化不足 0.22 rad 时，随后一秒名义抬脚高度由 7.1 cm 增至 10.5 cm。摆动中段若同一只脚同时接触多个表面，按足端雅可比转置产生向上卸载力矩。该处理仍可能在深板缝中失败。

### 训练从哪里开始

保持上一阶段第 1800 轮权重。[go2_actor.npz](go2_actor.npz) 是原策略，[initial_extra.npz](finetune/initial_extra.npz) 保存原价值网络和动作分布参数。二者拼合后与原 PyTorch 检查点的每个张量逐一相等。原检查点 SHA-256 为 `1ab8b3839597313e02b0a00d188f101a087bf613821c9ad500094ce94ceac596`。

训练用 8 块去墙地形裁片（310–317），指令包括随机航向下直行、变速、弧线、原地转向和指令切换。奖励兼顾前进及偏航跟踪、机身姿态、高度、足端滑移、关节动作变化和碰撞。192 个并行环境，每轮采集 32 步，共 1600 轮，即 9,830,400 个 50 Hz 样本。训练在一张 RTX 4090 上完成。与原始训练一致，MuJoCo 由 CPU 推进，GPU 负责 PPO。

第 399 号裁片上的 64 条固定指令序列各最长 10 s，按存活率减去速度误差、0.35 倍偏航速度误差和 0.005 倍倾角 RMS 均值选择检查点。第 400 轮得分最高，导出 [turn_actor.npz](turn_actor.npz)。[验证记录](../results/exploration/rough/eval.jsonl) 中，微调入口到第 400 轮的滤波偏航速度平均绝对误差由 0.179 降至 0.084 rad/s，倾角 RMS 均值由 4.04° 降至 2.38°。入口已经使用新指令编码，短时验证与下表中保留旧编码的冻结组分开统计。

## 对照试验

同一房间拓扑，改变门洞、构件高度和散布位置，种子 221–225。每种方法从 (2, 2) m 出发，共用地图、雷达、控制周期、速度限制和 1500 秒预算。先在 7 cm 组测试八种组合，观察到频繁失稳后，追加同布局、所有低矮构件高度减半的 3.5 cm 组，并在两档都追加板缝检测。共 90 次。两档数据分开报告。板缝检测是在观察失败后设计的探索性试验，尚待新地图验证。

| 控制与规划 | 运行参数 | 3.5 cm 平均覆盖 | 完成 | 7 cm 平均覆盖 | 完成 |
|---|---|---:|---:|---:|---:|
| 原平地 IK + 信息增益 | ik | 72.2% | 1/5 | 10.1% | 0/5 |
| 原平地 IK + 地形风险 | ik_risk | 86.9% | 3/5 | 29.8% | 0/5 |
| 原 PPO + 信息增益 | frozen | 83.1% | 2/5 | 57.2% | 0/5 |
| 原 PPO + 地形风险 | frozen_risk | 77.8% | 0/5 | 56.8% | 1/5 |
| 微调 PPO + 最近前沿 | nearest | 93.5% | 4/5 | 46.4% | 1/5 |
| 微调 PPO + 效用前沿 | utility | 100% | 4/5 | **77.1%** | 1/5 |
| 微调 PPO + 信息增益 | gain | 96.1% | 4/5 | 28.3% | 0/5 |
| 微调 PPO + 地形风险 | risk | **100%** | **5/5** | 45.5% | 0/5 |
| 微调 PPO + 板缝检测 | seam | 100% | 4/5 | 61.6% | 1/5 |

**怎样读表**

- 可达区覆盖率是从起点出发、半径 0.46 m 的圆盘能通行的连通平面中，被地图正确标为空闲的比例。几何评分只在试验后进行。低矮构件在平面投影下算可通行。100% 表示看清了这些地格，机器人只走过其中一部分。3.5 cm 风险组在全部自由格上的平均覆盖为 99.94%。
- 完成要求可达区覆盖率至少 99%，返回起点附近并经过 0.6 秒停车后距离不超过 0.35 m。每 20 ms 判断机身倾角超过 40° 或基座高度低于 14 cm 即记为跌倒。局部路线长期无进展会超时。失败后冻结最后一张地图，仍计入全组平均。接触高障碍单独计数，并非成功条件。
- **运控贡献**　在 3.5 cm 下固定信息增益规划，原 PPO 微调后平均覆盖由 83.1% 升到 96.1%，完成由 2 次增到 4 次，倾角 RMS 均值由 3.97° 降至 2.13°。两组都包含转向与脱困辅助。IK 组使用原先的另一套步态和控制参数。
- **规划贡献**　固定微调 PPO，3.5 cm 下信息增益换为地形风险后，至少一足接触起伏构件的控制周期占比由 50.4% 降至 31.6%，完成由 4 次增到 5 次。效用前沿 575.8 秒达到 95% 覆盖，风险法需要 689.2 秒。风险法平均行走 347.3 m，用时 941.1 秒，停车距起点平均 19.6 cm。5 次中有一次出现 2 个高障碍接触采样，4 次无高障碍接触。
- **强压力下的局限**　7 cm 时地形风险组 5 次都摔倒。效用前沿平均覆盖最高，5 次仅 1 次完成。板缝检测利用每个可见格内 25 个两厘米间距的高度样本，对局部高差追加软代价。它有 3 次摔倒、1 次受困、1 次完成。下面的 224 号视频选自唯一完成的一次，行走 496.1 m，有 96 个高障碍接触采样。5 个变体的均值不能代表实际救援成功率。
- **仿真假设**　位姿来自仿真真值，地面测高为理想化垂直采样。没有定位漂移、点云配准、回环优化、松动碎石或墙体二次坍塌。机械功统计关节功率绝对值的积分，电池电耗需要另建模型。最近前沿和效用前沿采用[文献中选点规则的本项目实现](literature.md)，没有运行外部完整 SLAM 系统。

![3.5 cm 对比结果](../results/exploration/rough/benchmark.png)

[3.5 cm 逐次数据](../results/exploration/rough/trials.csv) · [分组统计](../results/exploration/rough/summary.csv) · [覆盖曲线](../results/exploration/rough/curves.csv) · [45 份地图](../results/exploration/rough/maps.zip)

![7 cm 对比结果](../results/exploration/rough/stress/benchmark.png)

[7 cm 逐次数据](../results/exploration/rough/stress/trials.csv) · [分组统计](../results/exploration/rough/stress/summary.csv) · [覆盖曲线](../results/exploration/rough/stress/curves.csv) · [45 份地图](../results/exploration/rough/stress/maps.zip) · [224 号视频](../results/exploration/rough/stress/rough-seam.mp4) · [交互回放](../results/exploration/rough/stress/index.html)

## 如何复现

在仓库根目录安装 requirements.txt 中的依赖。基准使用 macOS arm64、Python 3.12、MuJoCo 4.2.0 和 NumPy 2.5.5。推理不需要 GPU。长时接触仿真对平台浮点差异敏感，跨平台复跑可能出现不同路径和终态。先跑单组，程序会保护已有结果。

```bash
python -m unittest discover -s exploration
python -m exploration.rough_run --out runs/example --seed 221 --mode risk --scale 0.5 --budget 1500
```

完整试验需要两个新的输出目录。汇总会重新计算几何指标，校验地图增量、PGM、终止条件、50 Hz 姿态、机械功与覆盖时间。制图依赖中文字体，视频另需 FFmpeg 与可用的 MuJoCo 渲染器。无显示器的 Linux 可配置 OSMesa。

```bash
for scale in 0.5 1; do
  dir="runs/paired-$scale"
  for seed in 221 222 223 224 225; do
    python -m exploration.rough_run --out "$dir" --seed "$seed" --mode all --scale "$scale" --budget 1500
  done
  python -m exploration.rough_summary --out "$dir"
done
python -m exploration.rough_dashboard --out runs/paired-0.5 --seed 221
python -m exploration.rough_compare --out runs/paired-0.5 --seed 221
python -m exploration.rough_overview --out runs/paired-0.5 --seed 221 --mode risk
python -m exploration.rough_movie --out runs/paired-0.5 --seed 221 --mode risk
python -m exploration.rough_dashboard --out runs/paired-1 --seed 224 --modes ik frozen risk seam
python -m exploration.rough_overview --out runs/paired-1 --seed 224 --mode seam
python -m exploration.rough_movie --out runs/paired-1 --seed 224 --mode seam
```

每包地图内按种子、方法分目录，包括 map.pgm、map.yaml、metrics.json 和 elevation.npy。高程单位为米，原点在左下方，数组按 [y,x] 排列，未测区域为 NaN。运行产生的 trace.npz 另含 50 Hz 全关节位姿、5 Hz 激光与指令、地图增量和机械功。视频直接渲染记录的状态。

### 可选的转向微调

Linux 训练需要 g++、OpenMP、MuJoCo 4.2.0 和支持 CUDA 的 PyTorch。实测训练进程使用 PyTorch 2.5.1+cu124、NumPy 1.26.4，地形生成使用主仿真环境。可以通过 PT 指定独立训练解释器。以下示例仅向训练进程开放物理编号 3 的 GPU。重新训练使用独立输出目录，生成的新权重不会自动替换仓库权重。

```bash
export R="$PWD/runs/train-turn"
export MJ="$(python -c 'import mujoco,pathlib;print(pathlib.Path(mujoco.__file__).parent)')"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)"
python -m exploration.finetune.maps
bash exploration/finetune/build.sh
"${PT:-python}" exploration/finetune/train.py --n 192 --threads 10 --iters 1600 --seed 9132
```

输出的 checkpoints/turn_actor.npz 是验证得分最高的策略。使用 --resume 从 latest.pt 恢复网络和优化器时，物理环境会重新初始化。
