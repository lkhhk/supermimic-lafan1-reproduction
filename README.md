# SuperMimic 单卡复现 · Unitree G1 / LAFAN1

在一张 RTX 4090 D 上训练 G1 全身动作跟踪策略。首轮运行配置为 50,000 次迭代，每 500 步保存一次。入选权重约在启动后 2 小时 10 分钟写盘。

| 检查点 | 完成动作 | 平均归一化回报 |
|---|---:|---:|
| 首轮末次保存（选定） | 40/40 | 0.875631 |
| 加载首轮权重后再训练约 55,000 步 | 39/40 | 0.875123 |

续训后有 23 条动作的回报提高，但 fallAndGetUp2_subject3 在第 7,885 / 8,195 步失败，因此选用首轮权重。这些结果衡量训练集在固定初态下的跟踪表现。

![训练曲线](results/training.png)

[逐动作回报与失败记录](results/lafan1_paired_scores.csv) · [训练指标快照](results/metrics.csv) · [权重下载](../../releases/tag/lafan1-v1)

## 运行环境

在 Linux / CUDA 环境中将 [SuperMimic](https://github.com/HybridRobotics/supermimic)（提交 5fb92297ab4fe3d86629d9f0c635334791bb0d5f）与 [mjlab_research](https://github.com/HybridRobotics/mjlab_research)（参考提交 379c55e88b1dec73f93943e524a879b2ebbf45c5）克隆为同级目录，按上游说明安装依赖。另行准备 G1 重定向、50 Hz 的 LAFAN1 动作库，使用 mjlab 的 packed 格式，动作名称可与结果 CSV 对照。以下命令在上游 supermimic 目录执行。REPRO 指本仓库的绝对路径，MOTIONS 指 packed 动作目录。

~~~bash
export MUJOCO_GL=disable WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file "$MOTIONS" --runner.run-name supermimic_lafan1_gencoord \
  --runner.max-iterations 50000 --runner.save-interval 500 --runner.log-interval 10
~~~

如需复现续训，在上游应用 patches/local-warmstart.patch，同一命令增加 --runner.checkpoint-dir 指向含 actor.pt、critic.pt、world_model.pt 的目录。历史续训配置为 270,000 步，提前结束。此模式恢复三个模型的权重，优化器与回放缓冲区重新初始化。

## 复查评测

下载同一 Release 中的两个 actor。actor.pt 为入选策略，continued_eval_actor.pt 为续训对照。每条动作在两组环境中均从首帧初始化，固定种子 42、足部摩擦 1.0，关闭观测噪声和域随机化。保持训练终止条件，运行到失败或动作末帧。每条动作的累计回报除以其完整控制步数与单步奖励上限 0.1 的乘积，对 40 条动作等权平均。

~~~bash
uv run python "$REPRO/scripts/paired_eval.py" --motions "$MOTIONS" \
  --previous /path/to/actor.pt --current /path/to/continued_eval_actor.pt \
  --output ./paired_eval_output
~~~

方法来自 [SuperMimic 论文](https://arxiv.org/abs/2610.28480)。训练及评测依赖上游代码与外部数据，本仓库收录本次实验的改动、结果和权重。
