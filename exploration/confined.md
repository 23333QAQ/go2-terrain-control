# Go2 在起伏地面和低顶板之间探索、建图与返航

[15 秒同步视频](../results/yaoqi/confined/gate-comparison.mp4) · [四组交互回放，下载后打开](../results/yaoqi/confined/index.html) · [单机近景](../results/yaoqi/confined/underpass.mp4) · [逐次结果](../results/yaoqi/confined/benchmark.csv) · [场景 XML](../results/yaoqi/confined/scene.xml)

![两台 Go2 进入同一低门。左侧触顶后跌倒，右侧下蹲通过](../results/yaoqi/confined/gate-comparison.png)

在 301 号地图，橙色顶板下方只有 32.9 cm 净空。两组从同一位置出发，仅按地形高程规划的 Go2 在 6.16 s 跌倒。加入净空规划和姿态控制后，Go2 在靠近顶板前开始屈腿，穿过低门再起身。最终行进 370.35 m，用时 957.4 s，停车点距起点 20.6 cm。视频按真实仿真时间同步，左侧终止后画面定格。

## 场景来源与改动

沿用 Miki 等人在 [ICRA 2024 论文图 3](https://arxiv.org/html/2403.00187v1#S3.SS5) 中先生成起伏地面、再叠加悬空障碍物的思路。移植 [ETH terrain-generator 的 WFC 核心](https://github.com/leggedrobotics/terrain-generator/blob/7be9d9a6ebbed7dc669486426184a4694bfd0bb6/terrain_generator/wfc/wfc.py)，[保留 MIT 许可](eth_wfc/LICENSE)。本实验自建适合 Go2 尺度的模块库、通道和探索任务，没有复原图中的精确随机实例，也没有使用 ANYmal 权重或复现论文的 3D 卷积网络。

![40 × 30 m 场地，橙色为有碰撞的顶板，蓝灰色为固定障碍](../results/yaoqi/confined/scene.png)

- **地面**由 20 × 15 个 2 m 方块组成。16 种二值角点模式共享相邻端点约束，WFC 用种子选择模式，再细分成平台、坡面、五级浅台阶和高低错开的碎板。角点高差 9.6 cm，碎板额外抬高 0.2–2.4 cm。扭曲面用六条斜板近似，物理表面有细小接缝。地面和顶板均由独立静态碰撞体组成。
- **上方**有 17 块水平或倾斜顶板。每个种子保留相同墙体平面布局，改变地形、挡块高度和入口条件。入口按种子轮换 32.9、46、54、62、70 cm。各地图有 4 或 5 道可下蹲横穿的水平低门。低于 31 cm 的位置由自适应方案绕开。斜板下同一通道的高侧和低侧可以有不同通行结果。
- **传感**使用世界坐标高度 17 cm 的水平扫描切片，覆盖 360°、540 束、量程 5.5 m、5 Hz。利用仿真位姿更新 10 cm 占据图。只在已测空闲格提供理想地面高程与竖直向上测得的顶板净空，未观测格保持未知。静态射线结果预计算后按可见性遮罩读取。该模型不含定位误差、深度噪声及真实相机遮挡，不等同于实机 SLAM。
- **控制**复用项目已训练的转向 PPO，50 Hz 产生 12 关节残差，400 Hz 力矩控制。四组步态都用 25 个局部高度样本将摆动足额外抬高至多 22 mm。自适应方案在身前约 1 m 预读净空，根据 40 cm 与所测净空的差值缩短髋足竖直参考，最大缩短 8 cm，变化率限制 12.5 cm/s。同步修正逆运动学与策略观测，避免 PPO 把下蹲当成姿态跟踪误差。身后保留 60 cm 检查距离，出门后逐渐恢复。下蹲由几何规则控制，本次没有重新训练 PPO。
- **探索**使用实时前沿、信息增益和路程代价选目标，局部跟踪只接收地图和位姿。没有指定访问顺序。无有效前沿后尝试返航，停稳后距起点不超过 35 cm 才记为返航。机身倾角超过 40° 或相对局部地面高度低于 14 cm 即终止。每次预算 1500 s。

[查看倾斜顶板细节](../results/yaoqi/confined/detail.png) · [查看机身下蹲近景](../results/yaoqi/confined/close.png)

## 配对实验

每种方案各运行 15 次，种子 301–315。表中平均值包括跌倒试次，按结束时的地图计算。

| 规划与姿态 | 平均覆盖率 | 返航 | 发生触顶的试次 | 水平低门穿越次数 |
| --- | ---: | ---: | ---: | ---: |
| 平面信息增益 | 15.51% | 0/15 | 15/15 | 0 |
| 加地面起伏代价 | 20.18% | 0/15 | 15/15 | 4 |
| 加净空检查，低于 40 cm 绕行 | 98.70% | 15/15 | 0/15 | 0 |
| 加净空检查，31–40 cm 自适应下蹲 | 99.10% | 14/15 | 0/15 | 140 |

**结论取决于任务目标。** 保守绕行的返航次数更多。自适应在 15 张地图的 63 个水平低门实例中穿过了 61 个，含往返共 140 次，平均建图覆盖率高 0.40 个百分点。305 号地图在 398.42 s 跌倒，覆盖率 86.54%，当时为常规站姿，附近没有顶板。其余 14 次自适应试验都覆盖了全部二维参考可达格并返航。前两组均缺少顶部感知，代表二维规划的局限。仅凭这些实验不能断言下蹲在任意场地都更快或更稳。

**计数口径**为机身中心进入水平低门投影后从对侧离开，按 50 Hz 位置统计。折返、擦边、斜顶和未完成的穿越不计，同一门多次通过分别计数。触顶检查覆盖每个物理子步，记录为发生接触的 50 Hz 控制帧数。触顶次数与受影响试次是不同指标。

**覆盖率**采用旧实验相同的二维定义。离线按半径 46 cm 的圆盘与墙体计算起点连通区域，共 66,419 个 10 cm 格。覆盖率为其中被正确标为空闲的比例。分母不按姿态或顶板高度调整，允许看到机器人未走过的格子。100% 仅表示这组二维栅格全部测到，不代表走遍每个点或完成体素重建。组间共享墙体和部分入口，15 个种子不代表 15 栋独立建筑。

**附加检查**

- [固定摆足高度的 60 次试验](../results/yaoqi/confined/fixed.csv)沿用原始摆足模板。自适应在 307 号地形拼接处跌倒，返航 14/15。追加地形抬脚后 307 通过，但 305 跌倒，返航总数没有提升。前 10 个种子参与过开发，311–315 为随后增加的五个种子。
- [直行通道的 36 组配对](../results/yaoqi/confined/corridor.csv)使用已知局部净空、6 m 直行、2 m 长顶板和 30 s 预算，净空 31/32/33 cm，起伏 0/1/2/3 cm，速度命令 0.20/0.32/0.42 m/s。保持原摆足模板，只切换下蹲功能。常规站姿 3/36 到达，均触顶。下蹲 36/36 无触顶到达。这是单通道控制测试，不能替代整图探索数据。

## 复现

整图记录来自 Ubuntu 22.04 x86-64、Python 3.12.13、MuJoCo 4.2.0、NumPy 2.5.5。通道测试与渲染在 macOS arm64 完成。接触与后续选路对数值差异敏感，相同种子跨硬件运行也可能在不同时间跌倒。以下命令在项目根目录执行，使用已安装 requirements.txt 的环境。独立复跑请使用新的输出目录。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export OUT=runs/yaoqi/replica
python -m unittest discover -s exploration -t .
python -m exploration.confined --seed 301 --out "$OUT/scene.xml"
python -m exploration.confined_run --seed 301 --mode all --out "$OUT/trials"
for s in $(seq 302 315); do
  python -m exploration.confined_run --seed "$s" --mode all --out "$OUT/trials"
done
python -m exploration.confined_summary --root "$OUT/trials" --out "$OUT/benchmark.csv"
python -m exploration.confined_map --root "$OUT/trials" --out "$OUT/index.html"
python -m exploration.test_duck > "$OUT/corridor.csv"
```

在 confined_run 命令中追加 `--fixed-lift` 并更换输出目录可以重跑固定摆足高度对照。每次输出 metrics.json、trace.npz、map.pgm 和 map.yaml。回放文件可在近期版本的 Safari 或 Chrome 本地打开，选择种子、切换净空与高程、点击地图放大或定位下蹲片段。XML 为 MuJoCo 查看器导出，地形放到默认可见组，保留仓库相对路径引用的 Go2 网格。仿真使用原始分组以区分地板和高度采样。

渲染另需 OpenGL、FFmpeg 的 libx264 与中文字体。回放读取记录的浮动基状态与关节角。301 号试验前 18 s 在两种摆足配置下记录相同，地形组在 6.16 s 已终止。视频只使用这段共同轨迹。

```sh
python -m exploration.confined_render --seed 301 --trace "$OUT/trials/301/adaptive/trace.npz" --video --at 8.24 --out "$OUT/video"
python -m exploration.confined_render_pair --root "$OUT/trials" --out "$OUT/video"
```
