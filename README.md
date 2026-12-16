# Code-GRPO

这是面向 Atari 2600 硬探索游戏 **Montezuma’s Revenge** 的代码生成强化学习项目，探索
Code-as-Solver、可验证奖励和 Qwen2.5-1.5B Code-GRPO。

## 为什么选它

Montezuma 是当前 RL 最典型的硬探索基准之一：

- 随机策略通常长期是 0 分；
- 需要找到钥匙、穿越房间、避开陷阱并完成多个子目标；
- 第一次有效奖励距离很远，普通 PPO/DQN 很容易永远学不到奖励；
- 在标准 Atari-57、200M 帧下，2026 年最新方法仍与人类 4,753 分有明显差距。

项目包含三条路线：

1. **PPO 基线**：验证环境和传统端到端强化学习链路；纯 PPO 不保证在 Montezuma 得分。
2. **Code-as-Solver**：让 LLM 读取画面和评估反馈，编写 Python 策略函数，再根据分数迭代修改。
3. **Code-GRPO**：让 Qwen 采样多条策略代码，在沙箱中真实执行，用代码合规性、原始游戏分数
   和有效行为作为可验证奖励，通过 GRPO + LoRA 微调模型。

详细路线见 [`docs/MONTEZUMA_ROADMAP.md`](docs/MONTEZUMA_ROADMAP.md) 和
[`docs/CODE_AS_SOLVER.md`](docs/CODE_AS_SOLVER.md)。

## 环境规格

- 游戏：`ALE/MontezumaRevenge-v5`
- 预处理：84×84 灰度、4 帧堆叠、frame skip 4
- Sticky actions：0.25
- 奖励裁剪：`[-1, 1]`
- 默认在失去生命时结束当前训练回合
- 单回合上限：27,000 次智能体决策（约 108,000 帧）

## 快速开始

需要 Python 3.12 和 [`uv`](https://docs.astral.sh/uv/)。

```bash
git clone git@github.com:DYHAI/Code-GRPO.git
cd Code-GRPO
uv sync
uv run python -m cha.check_env
```

当前 `ale-py` 安装包已包含本环境使用的合法整理版 ROM；环境检查成功即可直接训练。

## PPO 基线训练

```bash
./scripts/train_ppo.sh --total-agent-steps 100000 --seed 0
```

或者直接运行：

```bash
uv run python -m cha.train \
  --config configs/default.json \
  --total-agent-steps 100000 \
  --checkpoint-dir runs/ppo-montezuma
```

产物：

```text
runs/ppo-montezuma/
├── best.pt
├── latest.pt
└── metrics.jsonl
```

继续训练：

```bash
uv run python -m cha.train \
  --resume runs/ppo-montezuma/latest.pt \
  --total-agent-steps 1000000
```

## 评估

```bash
uv run python -m cha.evaluate \
  --checkpoint runs/ppo-montezuma/best.pt \
  --episodes 10 \
  --seed 0
```

当前评估使用确定性 argmax 策略，并输出每局原始游戏分数、均值、中位数、最小值和最大值。

## Code-GRPO：微调 Qwen 写策略代码

`Code-GRPO` 走的是“数学题 GRPO”式路线：固定提示让 Qwen2.5-1.5B 采样多条策略代码，
沙箱真实执行后得到三类可验证奖励：

1. **代码合规奖励**：语法、安全沙箱、可执行性、合法动作和非退化动作分布；
2. **游戏分数奖励**：原始 Montezuma 分数、首次正分奖励和目标分奖励；
3. **有效行为奖励**：动作熵、画面变化和存活，固定 NOOP 不获得该项奖励。

先验证奖励函数：

```bash
./scripts/validate_code_grpo.sh
```

在 NVIDIA GPU 训练机上：

```bash
./scripts/train_code_grpo.sh configs/grpo_qwen25_1_5b_cuda.json
```

16GB Mac 可尝试低内存 LoRA 配置：

```bash
./scripts/train_code_grpo.sh configs/grpo_qwen25_1_5b_mps.json
```

完整奖励设计、硬件预算和防奖励作弊说明见
[`docs/CODE_GRPO.md`](docs/CODE_GRPO.md)。

## Code-as-Solver：LLM 写策略代码

该路线不使用神经网络输出动作。LLM 根据 Montezuma 的规则、初始画面 ASCII 图、分数和
动作分布，编写一个 `select_action(observation, info, memory)` Python 函数。程序在受限
沙箱中运行代码，并把结果反馈给 LLM 继续修改。

本机 Qwen2.5-1.5B：

```bash
./scripts/code_solver.sh \
  --base-url http://127.0.0.1:8091/v1 \
  --model joker-zero \
  --iterations 5 \
  --seeds 0,1,2 \
  --max-steps 1000 \
  --target-score 100 \
  --out runs/code-solver
```

也可以改用已登录的 Codex CLI 作为写代码的 LLM：

```bash
./scripts/code_solver.sh \
  --provider codex-cli \
  --iterations 5 \
  --seeds 0,1,2 \
  --max-steps 1000 \
  --target-score 100 \
  --out runs/code-solver-codex
```

评估生成的最佳代码：

```bash
./scripts/evaluate_code_policy.sh runs/code-solver/best_policy.py \
  --seeds 100,101,102,103,104 \
  --max-steps 2000
```

输出位于 `runs/code-solver/`，包含每轮 LLM 原始回答、生成代码、评估结果、历史记录和
`best_policy.py`。完整机制与安全边界见
[`docs/CODE_AS_SOLVER.md`](docs/CODE_AS_SOLVER.md)。

首轮实际试验结果见
[`docs/EXPERIMENT_CODE_AS_SOLVER.md`](docs/EXPERIMENT_CODE_AS_SOLVER.md)：工具链已经
跑通，Codex 能生成多动作图像策略，但当前最佳策略在 5 个独立种子上仍是 0/5 正分。

## 测试

```bash
uv run pytest
uv run ruff check .
```

## 目录

```text
Code-GRPO/
├── configs/
│   ├── default.json
│   ├── grpo_prompts.jsonl
│   ├── grpo_qwen25_1_5b_cuda.json
│   └── grpo_qwen25_1_5b_mps.json
├── docs/
│   ├── CODE_AS_SOLVER.md
│   ├── CODE_GRPO.md
│   ├── EXPERIMENT_CODE_AS_SOLVER.md
│   └── MONTEZUMA_ROADMAP.md
├── scripts/
├── src/cha/
│   ├── check_env.py
│   ├── code_grpo.py
│   ├── code_solver.py
│   ├── config.py
│   ├── env.py
│   ├── evaluate_code.py
│   ├── evaluate.py
│   ├── llm_client.py
│   ├── model.py
│   ├── ppo.py
│   ├── sandbox.py
│   ├── train.py
│   └── train_code_grpo.py
└── tests/
```

## 结果记录规范

比较 Montezuma 时不要只挑单局最高分。至少记录：

1. 随机种子数量；
2. 平均分、中位数、最大值；
3. 是否出现首次正分；
4. 是否拿到第一把钥匙并离开起始房间；
5. 固定评估种子与训练配置；
6. 若声称 Atari-57 结果，必须同时遵守 sticky actions 和相同预处理。
