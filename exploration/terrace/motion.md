# 固定路线上的爬梯与低梁通行

[同步视频](https://github.com/23333QAQ/go2-terrain-control/blob/terrace-media/results/yaoqi/terrace/motion_baselines/media/comparison.mp4)　[逐次记录](../../results/yaoqi/terrace/motion_baselines/trials.csv)　[各类失败计数](../../results/yaoqi/terrace/motion_baselines/summary.json)　[完整任务](hard.md)

Miki 等人在 [ICRA 2024 论文第 IV-A 节](https://arxiv.org/html/2403.00187v1)用正常站高和持续下蹲作对照，要求机器人在 30 秒内到达 6 米外的目标。本实验沿用这两个对照思路与距离、时限，自行设计 Go2 测试通道。所有控制器走同一条中心线。这里没有探索选点、地图先验或移动障碍。

## 哪些量保持不变

- 六组共用 Go2 模型、接触参数、12 个关节的力矩限制、50 Hz 动作更新、400 Hz 物理步、同一速度跟踪器与参考步态。机身只在起点初始化。前进指令上限为 0.42 m/s，实际速度由仿真决定。
- 每条路线分别从[相同的 10 个初始位姿](climb.py)出发。每组含 10 次平地、30 次爬梯、30 次过梁与 90 次连续通行。楼梯每级深 42 cm，高度取 7.5、9、10 cm。横梁长 80 cm，梁底离地取 37、35.4、34 cm。组合路线把三种级高与三种净空完全交叉。
- 判定要求机身沿前进方向移动至少 6 米且不超过 30 秒。爬梯需依次在全部 6 个水平踏面记录到至少一只脚的支撑，并到达上层。低梁需机身中心确实进入梁下。碰梁、机身触地、倾角超过 40°、机身离地低于 14 cm、偏出中心线 70 cm 或超时均失败。详见[实现](motion_baselines.py)及[测试](test_motion_baselines.py)。
- 前五组共用同一个冻结的第 360 轮微调网络，保留其 12 维关节残差输出方式。改变下蹲命令会改变后续状态，后续关节动作也会随之变化。第六组使用独立的原策略权重，作为完整控制器对照。

## 结果

![每个高度组合的通过次数和单项成绩](https://raw.githubusercontent.com/23333QAQ/go2-terrain-control/terrace-media/results/yaoqi/terrace/motion_baselines/validation.png)

每一格均为成功次数。左侧三列和组合列采用本地 ARM64 记录，末列是 Linux x86_64 相同条件的复测。

| 方法 | 平地 /10 | 爬梯 /30 | 低梁 /30 | 组合 /90 | Linux 组合 /90 |
|---|---:|---:|---:|---:|---:|
| 正常站高 high | 10 | 26 | 10 | 22 | 22 |
| 固定下蹲 low | 10 | 2 | 30 | 6 | 15 |
| 同权重规则下蹲 rule | 10 | 26 | 30 | 75 | 89 |
| 微调 PPO learned | 10 | 27 | 30 | 79 | 74 |
| 微调 PPO 加净空保护 guarded | 10 | 27 | 30 | 78 | 74 |
| 原策略加规则下蹲 legacy | 10 | 30 | 30 | 90 | 90 |

正常站高将第 13 维下蹲量设为零。固定下蹲将参考腿长缩短 6 cm，保留相同的变化率限制。规则组直接用 25 个净空信号的最大值决定下蹲。学习组使用网络给出的第 13 维，最大下蹲量为 8 cm。保护组以探针信号为下蹲量设下限并缓慢释放，直线试验不包含交通制动。原策略组用旧的 80 维输入网络与相同净空规则。

**如何解读结果**

固定高姿态在组合路线中有 54 次触梁。固定低姿态单独过梁全部成功，却仅完成 2 次单独爬梯。微调 PPO 在 7.5 与 9 cm 级高的组合中通过 60/60，10 cm 时通过 19/30，其余为 9 次失稳和 2 次超时。该控制器胜过两种固定姿态，原策略配合规则下蹲在这批条件下最稳定。

在微调 PPO 和原策略加规则共同通过的 79 个组合条件中，微调策略有 65 次更快。两者的中位用时分别为 13.38 秒和 15.04 秒，逐对计算的节省时间中位数为 1.62 秒。此比较排除微调策略失败的 11 个条件，不能单凭速度选择控制器。

[Linux 复测](../../results/yaoqi/terrace/motion_baselines/linux/trials.csv)中，同权重规则下蹲和微调 PPO 的相对排名发生变化。两平台的接触轨迹有差异，使用相同的确定性条件，不把复测算作新的独立样本。两端均未发现微调 PPO 比原策略加规则更可靠。测试对比同一套冻结权重，尚未评估跨训练随机种子的方差。

[视频记录](../../results/yaoqi/terrace/motion_baselines/media/replay.json)采用起点 0、9 cm 级高、35.4 cm 梁下净空，四个画面共用模拟时钟，失败或到达后定格。原速展示固定下蹲组第 8.76 秒机身触阶、正常站高组第 10.58 秒碰梁、微调 PPO 第 13.34 秒通过和原策略加规则第 14.78 秒通过。该片段只代表一个起点。

## 复现

先按[仓库首页](../../README.md)准备环境，以下命令在仓库根目录运行。视频脚本会重新仿真所选案例，逐字段比对同机生成的 CSV。图表与视频需要中文字体，视频另需 FFmpeg、libx264 及可用的 MuJoCo 渲染后端。

```bash
D=runs/yaoqi/reproduction/motion
python -m exploration.terrace.motion_baselines --workers 4 --out "$D"
python -m exploration.terrace.motion_chart --root "$D"
python -m exploration.terrace.motion_movie --root "$D"
python -m unittest -v exploration.terrace.test_motion_baselines
```

接下来应优先验证 10 cm 台阶的失稳发生在哪个支撑相位，再将部署时使用的高度信号替换为带遮挡、噪声和延迟的估计值。完整任务中的净空保护与提前制动还需分别消融。
