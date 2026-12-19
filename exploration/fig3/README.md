# 在受限空间学习 Go2 的步态与下蹲

[17 秒同步回放](../../results/yaoqi/fig3/go2-trials.mp4) · [训练场全景](../../results/yaoqi/fig3/overview.png) · [策略文件](../../results/yaoqi/fig3/checkpoints/fig3_actor.npz) · [逐次试验 CSV](../../results/yaoqi/fig3/trials.csv)

![场景 0 前 1、4、10、23 个模块的生长过程，及悬空障碍加入前后](../../results/yaoqi/fig3/fig3.png)

## 场景来源与尺度

目标是还原 Miki 等人在 [ICRA 2024 论文](https://arxiv.org/html/2403.00187v1) 的[图 3](https://takahiromiki.com/explainers/confined-spaces/fig/fig3-procedural_terrain_v1.jpg) 中展示的地形构造过程。使用 ETH 的 [terrain-generator 固定版本](https://github.com/leggedrobotics/terrain-generator/tree/7be9d9a6ebbed7dc669486426184a4694bfd0bb6)（[MIT 许可](../../results/yaoqi/fig3/LICENSE-terrain-generator)）。这里的布局由新的随机种子生成，机器人换成 Go2，未复现 ANYmal 的整套感知与控制网络。

1. [generate.py](generate.py) 调用上游的 `OverhangingTerrainPattern`、`MeshTile` 和 `WFCSolver`。961 项配置经过旋转、镜像等得到 11,425 个带名称的变体，其中有几何重复。用反向边界索引加速连接，逐边校验拼接。每幅地图是 20 × 20 块，每块 2 × 2 米。
2. 保留阶梯和架空平台的实体及其下方空隙。坡道和噪声岩面按 2 厘米采样。每块有 50% 概率添加上方障碍。选中的块中约 82% 用直立方块阵列，18% 用带旋转的箱体。为适应 Go2，把其中占全部选中块约 24% 的阵列平均净空设为 32.5 至 36.2 厘米，标准差 0.6 厘米。地形高度维持原尺寸。
3. [physics.py](physics.py) 把同一份 `solids.npz` 转成 MuJoCo 碰撞体和观测层。每幅图用 512 条向下射线和 512 条向上射线比对碰撞高度和观测。图 0 有 197 个楼梯模块、86 个噪声地形模块、63 个坡道模块和 2,722 个上方碰撞方块。渲染用相同几何，光照和相机单独设置。

**表示限制**　每个平面位置仅保存最高地表和最低悬空障碍底面，来自已知几何。控制器未做多层通道推理、相机建图或未知环境自主选路。此前的建图覆盖率不能直接套用到这组图上。

## 评测结果

同一组固定短路线，每种控制器各运行一次。9 号图用于第一次测试。第二轮训练只按 8 号验证图选权重，之后用新生成的 10 至 12 号图再测。4 张图均未进入训练。所有方法共用相同的起点、终点、直线跟踪器、随地表起伏调节的抬脚高度、逆运动学和关节力矩控制。

| 方法 | 常规地形 | 低顶路段 | 大高差附近 | 到达目标 | 触顶 | 失稳或机身撞地 |
|---|---:|---:|---:|---:|---:|---:|
| 原有 PPO | 127/128 | 2/128 | 21/128 | 150/384（39.1%） | 139 | 89 |
| 原有 PPO 加规则下蹲 | 128/128 | 123/128 | 23/128 | 274/384（71.4%） | 9 | 93 |
| 再训练 PPO | 127/128 | 118/128 | 24/128 | 269/384（70.1%） | 18 | 96 |

| 地图 | 原有 PPO | 规则下蹲 | 再训练 PPO |
|---|---:|---:|---:|
| 9 | 38/96 | 69/96 | 68/96 |
| 10 | 36/96 | 70/96 | 66/96 |
| 11 | 41/96 | 71/96 | 67/96 |
| 12 | 35/96 | 64/96 | 68/96 |

相对原有策略，重新训练后多到达 119 个目标，触顶减少 121 次。与规则下蹲相比少到达 5 个目标。只比较了一个训练随机种子，未做跨训练种子的显著性检验。[首张测试图](../../results/yaoqi/fig3/logs/test.jsonl)和[三张追加图](../../results/yaoqi/fig3/logs/extra.jsonl)还提供姿态、速度误差等指标。

### 如何理解一次成功

- [routes.py](routes.py) 从几何中选取可站立的起点，沿 16 个朝向之一指定 2.6 至 3.2 米的直线目标。测试图每种难度 32 条。10 秒内沿路线前进达到指定长度、横向偏差不超过 30 厘米且没有触发失败，记为成功。碰到顶板、机身撞地、倾角超过 40°、离地过低、严重偏航离线或越界等会终止。超时同样失败。
- 分类使用中线两侧各 20 厘米、向终点后延伸 30 厘米的几何采样。低顶组要求中线至少 5 个采样点净空小于 38 厘米。大高差组要求纵向单步变化至少 11 厘米或整体高度跨度超过 40 厘米，可能包括从台阶旁通过的路线。
- **24/128 不能解读为爬上 24 段楼梯。** 以路线剖面的终点采样相对起点上升至少 20 厘米为条件，大高差组有 54 条这样的路线。再训练 PPO 到达其中 3 个目标，其中只有 2 次沿实际机身中心轨迹的地面净升也达到 20 厘米。低顶组的 118 次成功中，113 次机身中心轨迹确实进入了低于 38 厘米的区域。
- [逐次记录](../../results/yaoqi/fig3/trials.csv) 里的 `base_ground_rise_m` 是机身中心下方地面的终点与起点之差，`base_ground_range_m` 是全程极差，`min_base_clearance_m` 是沿该轨迹的最小净空，空值表示未探到上方障碍。它们不代表四个足端都接触过对应台阶，触顶按全身物理接触单独统计。

[回放](../../results/yaoqi/fig3/go2-trials.mp4) 选取图 9 的两条路线，用记录的 50 Hz 机身位姿和关节角在 MuJoCo 中按原速回放。路线 07 最低净空 33.1 厘米，原策略第 0.70 秒触顶，训练后第 6.28 秒穿出并到达。路线 62 是净升约 38.9 厘米的起伏岩坡，两者均成功，耗时分别为 9.78 和 7.88 秒。路线编号从零开始。渲染时裁去远处物体，终止后对应画面定格。

## 训练方式

[sim.cpp](sim.cpp) 使用 CPU 上的 MuJoCo 与 OpenMP 并行仿真。关节力矩每秒更新 400 次，策略每秒更新 50 次。[train.py](train.py) 在一张 RTX 4090 上用 PyTorch 更新网络。原策略的 80 个输入和 12 个关节残差保留，在输入末尾加上 25 个局部净空信号和当前下蹲量。第 13 个动作控制身高，最多下降 8 厘米，下降或回升速度上限 12.5 厘米每秒。

原有 PPO 的新输入权重和新输出初始为零。规则基线直接用最强净空信号驱动下蹲。再训练策略同时优化 PPO 损失和净空辅助损失，推理时由网络给出下蹲动作。网络使用理想局部高程和净空，尚未加入传感器噪声或实机验证。

| 阶段 | 数据与选择 | 结果 |
|---|---|---|
| [第一轮](../../results/yaoqi/fig3/logs/validation.jsonl) | 图 0 至 7 各 384 条路线，逐步加入低顶和大高差。192 个环境，每轮 32 步，共 600 轮 | 3,686,400 步。图 8 在第 360 轮达到 75/96，保留该权重 |
| [第二轮](../../results/yaoqi/fig3/stairs/logs/validation.jsonl) | 从上述权重继续，大高差路线上采样至原来的 6 倍，平缓地面约束输出接近原策略，共 720 轮 | 4,423,680 步。后续检查点最高 72/96，未替换第一轮权重 |

选择只看图 8 的成功条数，同分再比平均进度。测试没有参与梯度更新。第二轮起点是第一轮最优点，所以其日志中第 0 轮仍为 75/96。

## 用存档几何复现

从仓库根目录执行。完整构建用 Linux、g++、OpenMP 和 MuJoCo 4.2.0。物理环境使用 Python 3.12 和仓库的 requirements.txt。训练环境使用 Python 3.10、NumPy 1.26.4 和带 CUDA 的 PyTorch 2.5.1。下方的 `PT` 指向训练解释器，`python` 指向物理环境。若同一环境已装齐可直接用同一个解释器。训练数据和临时目录放在独立、可写的实验目录下。

```bash
export REPO="$PWD"
export P="$REPO/runs/yaoqi/fig3-reproduction"
export PT="${PT:-$(command -v python)}"
export MJ="$(python -c 'import mujoco,pathlib; print(pathlib.Path(mujoco.__file__).parent)')"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)"
R="$REPO/results/yaoqi/fig3"
mkdir -p "$P/data"
ln -s "$R/scenes" "$P/scenes"
cp "$R"/data/*.txt "$P/data/"
python -m exploration.fig3.physics --root "$P" --ids 0 1 2 3 4 5 6 7 8 9 10 11 12
bash exploration/fig3/build.sh
```

### 直接复测权重

```bash
"$PT" -m exploration.fig3.evaluate --data "$P/data" --device cuda:0 \
  --actor "$R/checkpoints/fig3_actor.npz" --iteration 360 --out "$P/check" --save-traces
python -m exploration.fig3.audit --data "$P/data" --traces "$P/check" --out "$P/check/trials.csv"
cmp "$R/trials.csv" "$P/check/trials.csv"
python -m unittest discover -s exploration -t .
```

复测仅需构建 9、10、11、12 四张图。可用 `--device cpu` 做无 GPU 推理。设备或库版本变化可能使接触动力学逐渐分叉。写出完整轨迹时请使用新的输出目录。存档的 `test/replay.npz` 包含图 9 三种控制器的所有轨迹、步数和终态，轨迹按各自的 `ticks + 1` 截取。

### 重新训练

```bash
"$PT" -m exploration.fig3.train --n 192 --threads 20 --iters 600 --eval-every 60
bash exploration/fig3/refine.sh
```

第一轮中断时用原参数加 `--resume` 继续，物理环境重新初始化。若需重新抽取路线，可在物理构建后运行 `python -m exploration.fig3.routes --data "$P/data" --ids 0 1 2 3 4 5 6 7 8 9 10 11 12`。复现存档结果优先使用已提供的路线与几何。

### 从上游重新生成地形

这是可选步骤。示例把新几何放在独立目录，避免影响已链接的场景。依赖版本对应生成时使用的 Python 3.10 环境。上游模块导入时会初始化部分模板，重新生成时库版本和随机状态可能影响具体几何。

```bash
U="$P/terrain-generator"
git clone https://github.com/leggedrobotics/terrain-generator.git "$U"
git -C "$U" checkout 7be9d9a6ebbed7dc669486426184a4694bfd0bb6
"$PT" -m pip install numpy==1.26.4 trimesh==4.11.2 open3d==0.19.0 \
  scipy==1.15.3 networkx==3.4.2 opencv-python==4.11.0.86 matplotlib==3.10.8 \
  rtree==1.4.1 perlin-numpy==0.0.1 alive-progress==3.3.0 fast-simplification==0.2.0
PYTHONPATH="$U:$U/examples:$REPO" MPLBACKEND=Agg OPEN3D_CPU_RENDERING=true \
  "$PT" -m exploration.fig3.generate --out "$P/generated/scenes" --ids 0 1 2 3 4 5 6 7 8 9 10 11 12
```

### 渲染与视频

图 3 对照渲染需要 embreex。视频需要可用的 MuJoCo 渲染后端、FFmpeg、Pillow 和中文字体。无显示器的 Linux 可配置 EGL。

```bash
python -m pip install embreex==4.4.0.post1
python -m exploration.fig3.render --scene "$R/scenes/0" --out "$P/views" --width 1440 --samples 24 --ss 2
python -m exploration.fig3.replay --scene "$R/scenes/9" --replay "$R/test/replay.npz" --out "$P/movie"
```
