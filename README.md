# Go2 四足机器人在受限空间中的运动控制与自主建图

Go2 能否在同一段路线里爬完楼梯，再压低机身穿过横梁？我们用 MuJoCo 把这个问题拆成两项试验。先固定路线检验姿态控制，再让机器人依据扫描结果自主选路、避让移动障碍并返航。

[四种策略同步视频，17 秒](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/motion_baselines/media/comparison.mp4)　[完整探索视频，42 秒](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/guarded/terrace.mp4)　[离线三维回放](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/guarded/index.html?raw=true)

![同一起点下四种控制策略的同步仿真，失败画面停在首次接触时](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/motion_baselines/media/comparison.png)

## 先看哪组实验

| 问题 | 实验与主要发现 | 数据 |
|---|---|---|
| 固定姿态能否连续上楼、过梁？ | [6 米配对试验](exploration/terrace/motion.md)中，固定正常站高通过 22/90，固定下蹲通过 6/90，微调 PPO 通过 79/90，原策略配合规则下蹲通过 90/90。 | [本地 960 次](results/yaoqi/terrace/motion_baselines/trials.csv)和[Linux 同条件复测](results/yaoqi/terrace/motion_baselines/linux/trials.csv) |
| 换成不规则地形会怎样？ | 在 [4 张测试图](exploration/fig3/README.md)的 384 条路线中，原 PPO、规则下蹲、微调 PPO 分别到达 150、274、269 个目标。 | [1,152 条轨迹指标](results/yaoqi/fig3/trials.csv) |
| 能否边走边建图并回到起点？ | 在[有横穿车辆的双层场地](exploration/terrace/hard.md)，保护版返航 17/20，平均地面覆盖率 94.64%。规则下蹲组返航 18/20。 | [80 次验证](results/yaoqi/terrace/hard/validation/trials.csv) |

首行和第三行采用本地 ARM64 数据。成功次数以具体条件为分母。固定路线试验衡量通行能力，完整任务还受路径规划和动态避让影响。项目使用理想局部高程与净空探针，建图使用仿真位姿和命中类别。结果仅适用于当前仿真条件。

## 快速复现

从仓库根目录运行。模型和推理权重已随仓库存放，下面的仿真使用 CPU。建议采用 Python 3.12。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
D=runs/yaoqi/reproduction
python -m exploration.terrace.run --hard --guarded --out "$D/mission"
python -m exploration.terrace.viewer --root "$D/mission" --out "$D/mission/index.html"
python -m exploration.terrace.motion_baselines --workers 4 --out "$D/motion"
python -m unittest discover -s exploration -t .
```

下载或打开生成的 `index.html` 可逐帧查看点云、轨迹和踏面接触。大文件保存在 [terrace-media 分支](https://github.com/23333QAQ/go2-terrain-control/tree/terrace-media/results/yaoqi/terrace)，主分支包含仿真、训练和评测代码、权重、逐次记录及[早期实验索引](EXPERIMENTS.md)。

## 来源与范围

地形构造和固定姿态对照参考 Miki 等人的 [ICRA 2024 论文](https://arxiv.org/html/2403.00187v1)。本项目以 [ETH 的开源生成器](https://github.com/leggedrobotics/terrain-generator)构造地形，采用 [MuJoCo Menagerie 的 Go2 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)。[地形许可](results/yaoqi/fig3/LICENSE-terrain-generator)和[机器人模型许可](unitree_go2/LICENSE)随仓库保存。实验使用本项目训练的 Go2 控制器，未复现论文中的 ANYmal 硬件与完整感知网络。
