# Code-as-Solver 路线

## 核心思想

不让神经网络直接输出动作。由 LLM 阅读游戏规则、初始画面、评估结果和失败统计，编写一个
Python 策略函数：

```python
def select_action(observation, info, memory):
    return action_id
```

`observation` 是 `(4, 84, 84)` 的 uint8 灰度帧栈，`memory` 在单局中持续保存。
生成代码由受限沙箱执行，得到原始 Atari 分数后，再把结果反馈给 LLM，让它改写策略。

## 单轮闭环

1. 向 LLM 提供 Montezuma 规则、18 个动作含义和初始画面 ASCII 图；
2. LLM 返回完整 `select_action` 源码；
3. AST 检查危险代码、非法 import、私有属性与文件/网络访问；
4. 在固定种子上运行多局，记录原始分数、存活长度、动作分布、熵、窗口变化和终局画面；
5. 把结果、终局 ASCII 画面和上一版代码反馈给 LLM；
6. LLM 提出新版代码，循环直到达到目标分数或完成指定轮数。

## 运行

本地 Qwen2.5-1.5B（OpenAI 兼容接口）：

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

外部兼容 API：

```bash
export LLM_BASE_URL=https://your-provider/v1
export LLM_MODEL=your-model
export LLM_API_KEY=...
./scripts/code_solver.sh --iterations 10
```

当前机器若已登录 Codex CLI，也可以直接用更强的 `codex exec` 模型写代码：

```bash
./scripts/code_solver.sh \
  --provider codex-cli \
  --reasoning-effort low \
  --model codex-default \
  --iterations 5 \
  --seeds 0,1,2 \
  --max-steps 1000 \
  --target-score 100 \
  --out runs/code-solver-codex
```

为多模态模型开启后，每轮会额外发送起点、中段、终点的真实画面拼图
`observation.png`。中断后用 `--resume --iterations N` 继续，已生成代码会被重新评估，
并从最后一轮继续迭代。

独立评估最佳代码：

```bash
./scripts/evaluate_code_policy.sh runs/code-solver/best_policy.py \
  --seeds 100,101,102,103,104 \
  --max-steps 2000
```

## 产物

```text
runs/code-solver/
├── initial_screen.txt
├── history.json
├── summary.json
├── best_policy.py
├── best_evaluation.json
└── iter_00/
    ├── response.txt
    ├── code.py
    └── evaluation.json
```

## 边界

- 策略只能看到公开灰度画面和当前步数，不使用 ALE 内存或隐藏游戏状态。
- 沙箱阻止文件、网络、进程和动态代码执行，但 LLM 生成的仍然是本机 Python；正式接入不可信
  远程模型时，建议把评测放进独立容器。
- Montezuma 的奖励非常稀疏，小模型在短预算下得到 0 分是常见现象。该实验首先验证
  “读画面 → 写代码 → 执行 → 反馈 → 修正”的闭环，最终目标才是稳定正分和通关率。
