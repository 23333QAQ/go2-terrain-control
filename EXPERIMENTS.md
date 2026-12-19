# Go2 四足机器人运动控制与自主探索

## 高难度受限空间中的动态避障和三维建图

[观看 42 秒同步视频](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/guarded/terrace.mp4) · [下载离线三维回放](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/hard/guarded/index.html?raw=true) · [全景](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/hard/guarded/scene.png) · [80 次验证](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/hard/validation/comparison.png) · [方法、限制与复现](exploration/terrace/hard.md)

沿用 [ETH 论文图 3](https://arxiv.org/html/2403.00187v1) 的地形拼接和悬空障碍设计，把本项目训练图中的模块重新组合到 14.4 × 10.8 米场地。Go2 连续踏上六级 9 厘米台阶，在上平台让行横穿的搬运车，再绕过错位挡墙、沿坡道下行、穿过低梁并返航。演示采用冻结的微调 PPO 和额外的减速、净空保护。使用仿真位姿和理想类别标签融合激光扫描。

![搬运车横穿时的机器人与已观测地图](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/hard/guarded/yield.png)

本地演示从空地图开始，最终观测到 97.82% 的参考地面格。另做 20 组配对验证，保护版平均覆盖率为 94.64%，返航 17 次。原微调控制器返航 15 次，规则下蹲组返航 18 次。[逐次数据](results/yaoqi/terrace/hard/validation/trials.csv)包含所有失败。较大的视频、点云和轨迹放在 [terrace-media 分支](https://github.com/23333QAQ/go2-terrain-control/tree/terrace-media/results/yaoqi/terrace/hard)。

## 连续上楼与双层场地激光建图

[观看 43 秒同步视频](results/yaoqi/terrace/terrace.mp4) · [下载离线三维点云回放](results/yaoqi/terrace/index.html) · [场景与最终地图](results/yaoqi/terrace/overview.png) · [对照结果](results/yaoqi/terrace/summary.png) · [复现说明](exploration/terrace/README.md)

Go2 在 14.4 × 10.8 米的场地内从空白地图出发，沿指定方向登上 6 级楼梯，每级高 7.5 厘米。到达平台后，根据激光扫描选择下一处观测位置，经北侧坡道下行，穿过 35.4 厘米高的门梁并返航。

![四足机器人爬楼和同步更新的高程地图](results/yaoqi/terrace/stairs.png)

演示记录了 367 帧扫描和 145,460 个点，地面观测覆盖率为 99.51%。建图采用仿真真值位姿和理想命中标签。另在同一建筑的 10 种碎块布局上做对照，微调 PPO 配合信息增益选点，60 秒平均覆盖率为 98.40%，9 次返航，1 次失稳。

## ETH 图 3 地形上的 Go2 强化学习

[17 秒训练前后回放](results/yaoqi/fig3/go2-trials.mp4) · [40 米全景](results/yaoqi/fig3/overview.png) · [训练细节和复现](exploration/fig3/README.md) · [1,152 条试验记录](results/yaoqi/fig3/trials.csv) · [策略权重](results/yaoqi/fig3/checkpoints/fig3_actor.npz)

用 ETH 开源模块和波函数坍缩求解器拼接楼梯、平台、岩坡，再添加有碰撞的悬空障碍。下面展示训练图 0 的实际几何和相同视角下的变化。图中布局由本次随机种子生成。

![训练图 0 的拼接顺序及添加悬空障碍前后对照](results/yaoqi/fig3/fig3.png)

4 张测试图共 384 条短路线。原 PPO 成功 150 条，原 PPO 加规则下蹲成功 274 条，重新训练的 PPO 成功 269 条。收益集中在低顶通行，大高差上行仍困难。这个实验测量局部运控，下面的自主探索与建图结果来自早期场景。

## Go2 自主穿越低顶通道并建图

[15 秒同步对比视频](results/yaoqi/confined/gate-comparison.mp4) · [下载离线交互回放](results/yaoqi/confined/index.html) · [实验设计和复现](exploration/confined.md) · [全部 60 次结果](results/yaoqi/confined/benchmark.csv)

在 40 × 30 m 的起伏场地中，Go2 根据已测顶板净空，选择下蹲穿越或绕行。场景参考 ETH 在 ICRA 2024 发表的受限空间研究，使用其 WFC 求解器改编版和 17 块有碰撞的顶板。原 PPO 负责步态残差，逆运动学调节身高，仿真提供位姿和可见区域的理想高程、净空。

15 个地形种子中，自适应方案穿越水平低门 140 次，零触顶，14 次返航。平均二维建图覆盖率为 99.10%。保守绕行 15 次均返航，覆盖率为 98.70%。

![蓝灰色固定障碍之间的橙色顶板和起伏地面](results/yaoqi/confined/scene.png)

## 起伏废墟中的 PPO 运控与自主建图

Go2 在 40 × 30 米的震后楼层里从空白地图出发，跨过断板、碎砖和横梁，探索 13 个房间并尝试返回起点。此前的复杂地形 PPO 经转向微调后负责关节控制，规划器根据实时激光地图和已测高程选路。仿真提供位姿。

**共 90 次对照试验。** 3.5 cm 起伏下，原步态配合信息增益完成 1/5，微调 PPO 配合地形风险规划完成 5/5。7 cm 起伏下，同一风险方案完成 0/5，所有方案最多完成 1/5。完整报告列出了每组的覆盖率、跌倒和超时。

[实验设计、结果与复现](exploration/rough.md) · [四组同步视频](results/exploration/rough/comparison.mp4) · [原速步态视频](results/exploration/rough/rough-risk.mp4) · [下载交互回放](results/exploration/rough/index.html) · [7 cm 压力测试](results/exploration/rough/stress/benchmark.png)

![Go2 在起伏地面的探索轨迹与实际落足](results/exploration/rough/scene.png)

## 平地对照实验与激光建图

在 40 × 30 米、13 个房间的 MuJoCo 仿真中，Go2 靠 12 个关节的力矩控制行走和转向。机器狗从空白地图开始，根据局部扫描发现门洞，选择尚未探索的方向，再沿已知通路返回起点。实验使用仿真位姿，地面平坦，障碍物需要绕行。

[文献与四组基线](exploration/literature.md) · [代码与复现](exploration/README.md) · [离线交互回放，下载后打开](results/exploration/index.html) · [原速行走](results/exploration/walkthrough.mp4) · [同步对比视频](results/exploration/comparison.mp4)

![五组门洞布局上的覆盖曲线](results/exploration/benchmark.png)

## Go2 在凸台地形上的摆动足轨迹与关节限位

在同一段 8 cm 凸台上，Go2 的落脚点和关节增益保持不变，只调整抬脚轨迹，就能观察到两种不同的通行结果。这个 MuJoCo 实验用单腿解析逆运动学、支撑力分配和关节 PD 控制，分析足端为什么会在落地前碰到台阶边缘。

[观看 17 秒同步对照视频](results/Go2-8cm.mp4) · [结束姿态](results/finish.png) · [对照数据](results/comparison.csv) · [高度误差实验](results/height_error.csv)

![左前足接近台阶时，固定余量轨迹提前碰到棱边，自适应轨迹越过棱边](results/first-step.png)

下表是视频中较硬足底接触设置下的单次仿真结果。视频对首次上台做了慢放和定格，时间读数为仿真时间。

| 摆动足轨迹 | 前进距离 | 最大绝对横滚角 | 最大绝对俯仰角 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 固定抬脚余量 | 0.38 m | 27.34° | 30.89° | 未通过 |
| 地形自适应 | 1.04 m | 1.83° | 1.61° | 通过 |

模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)，保留模型、网格与 [原许可证](unitree_go2/LICENSE)。结果由本目录的控制程序生成。模型有浮动基座和 12 个驱动关节。仿真只在初始化时设定位姿，之后靠关节力矩和地面接触运动。视频从状态记录回放。

## 复现

已在 macOS arm64、Python 3.12、MuJoCo 4.2.0 运行。在已安装 Git 和 uv 的 macOS 或 Linux 环境下运行下列命令。若已进入仓库目录，可跳过前两行。主实验无需 GPU、ROS 或深度学习框架。模型随包提供。

```sh
git clone https://github.com/23333QAQ/go2-terrain-control.git
cd go2-terrain-control
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python experiment.py
.venv/bin/python sensitivity.py
```

运行会更新两份表和 8 cm 较硬接触组的轨迹记录。若要重制视频，另需 FFmpeg（带 libx264）、可用的 MuJoCo 渲染环境和中文字体。macOS 默认使用冬青黑体。其他系统可先将环境变量 GO2_FONT 设为本机中文字体文件路径，再运行 `.venv/bin/python video.py`。仓库已包含视频，可跳过这一步。

## 控制方案

- 目标行程 1 m。凸台从 x=0.30 m 延伸到 0.70 m。初始前足 x=0.20 m，后足 x=−0.20 m。每次迈步 0.20 m，台阶棱线正好位于跨阶摆动中点。
- 按左后、左前、右后、右前的顺序迈步。先按预设载荷比例把机身投影移入支撑三角形，摆动腿卸载，另三腿分担体重。机身参考保持水平，高度跟随加权支撑面。每次摆动 0.46 s，完整仿真 19.95 s，目标平均速度约 0.05 m/s。
- 两组都知道落足高度，使用相同的步序、水平轨迹、目标落足点、机身参考和关节增益。设 u 为归一化摆动相位，S(u)=10u³−15u⁴+6u⁵。水平前进方向采用 S 插值。下述 z 指足底高度，逆解时加回球形脚半径 22 mm。
- 固定余量方案用 z=z₀+(z₁−z₀)S(u)+0.035[1−cos(2πu)]/2。自适应方案在起落高度不同时，用两段 S 插值经过 z₀、max(z₀,z₁)+0.035、z₁，峰值位于摆动中点。同高度迈步时两者轨迹一致。上 8 cm 台阶时，两组参考足底在棱线处分别高 7.5 cm、11.5 cm。实际脚有半径，可能在中心过棱前就发生接触。
- 逆解见 experiment.py 的 ik 函数。从世界坐标减去水平机身参考位置及每条腿的髋部偏置，再解外展角和矢状面两连杆角。计入髋侧偏置 95.5 mm、大腿和小腿长度各 213 mm 及足部中心沿小腿局部 x 轴 −2 mm 的偏移。用 MuJoCo 正解回代两组 8 cm 参考轨迹，最大坐标残差低于 1e−12 m。该检查反映数学一致性，实际足部运动仍有跟踪偏差。
- 500 Hz 闭环将关节角和角速度误差乘以 Kp=180、Kd=4，补偿模型偏置力和期望运动的黏性阻尼，再减去 JᵀF。F 为地面对脚的预期竖直支撑力，按预设比例分配总重，最后依照关节力矩限制截断。没有在线平衡优化器，触地记录仅用于分析。不要把参数直接下发实机。

## 结果和边界

[comparison.csv](results/comparison.csv) 中每行是一个确定性工况。0、2、4、6、8 cm 五种高度，两种轨迹、两套足部接触模型，共 20 次。original 保留模型默认参数。firm 将足部 solref 第一项改为 0.008 s、solimp 前三项改为 0.90、0.95、0.001，减小软接触下的沉陷。视频使用 firm。

本实验的通过标准为结束时机身前进至少 0.90 m，四只球形脚的后缘均越过 0.70 m，全程横滚和俯仰绝对值均低于 30°。max_roll_deg 和 max_pitch_deg 为全程绝对峰值。原模型下固定方案跨 8 cm 凸台时翻倒，欧拉角接近 180°，只宜按失败工况解读。不能用单次通过情况推断随机地形成功率或极限越障高度。

[height_error.csv](results/height_error.csv) 把规划高度设为实际高度加 map_error_mm。sensitivity.py 在 6、8 cm 实际凸台上各测 6 种误差。以 286 mm 为机身相对加权支撑面的名义高度，检查所有时刻所有关节与上下限的最小间距。若不足 0.020 rad，每次下降 2 mm 搜索可行参考。out_of_range 和 low_margin 对应规划被拒、没有执行的轨迹，replanned 对应重规划后实际完成的仿真。8 cm 估为 9 cm 时，原参考左前膝超限 0.04069 rad。降到 278 mm 后最小参考余量约 0.03884 rad，完成通过。这是离线检查，不能保证任意地形下的整机无碰撞。

fixed.npz 和 adaptive.npz 记录两组 8 cm 工况。时间为采样序号乘 0.002 s。qpos 为浮动基位姿和 12 个关节角，feet 为脚球心世界坐标，ref_foot 为参考值，swing 为摆动腿序号，−1 表示计划四足支撑。腿序为左前、右前、左后、右后。platform_contact 指 MuJoCo 接触列表中的脚与凸台配对，可能含接触裕量。roll 和 pitch 单位为度。未接入在线地形感知、PPO 或 SuperMimic。
