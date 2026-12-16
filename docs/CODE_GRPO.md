# Code-GRPO：用可验证奖励训练 Qwen 写策略代码

## 和数学题 GRPO 的对应关系

数学题 GRPO：

```text
题目提示 → 采样多个解答 → 答案解析器打分 → 组内相对优势 → 更新模型
```

Code-GRPO：

```text
Montezuma 策略提示 → 采样多个完整 select_action 函数 → 沙箱执行游戏打分
→ 组内相对优势 → LoRA 更新 Qwen2.5-1.5B
```

模型输出的不是动作，而是可执行 Python 代码。

## 可验证奖励

实现位于 `src/cha/code_grpo.py`，奖励彼此独立，TRL 会分别记录并加权求和。

### 1. ComplianceReward

- 未通过 AST 与安全沙箱：`-2.0`
- 通过静态检查但运行时出错：`-0.5`
- 可执行：`1.0`
- 全部评估种子完成动作循环：`+0.5`
- 动作熵 ≥ 0.05：`+0.5`
- 动作熵 ≥ 0.2：`+0.3`
- 画面变化 ≥ 0.5：`+0.2`

固定 NOOP 虽然安全，但拿不到动作多样性和画面变化奖励。

### 2. GameScoreReward

- 达到目标分：`+2.0 * target_rate`
- 首次正分：`+1.0 * positive_rate`
- 平均分对数进展：最高 `+1.5`
- 最高分对数进展：最高 `+0.5`

Montezuma 的奖励极稀疏，所以首次正分单独奖励，避免被“安全但永不探索”的代码主导。

### 3. BehaviorReward

- 动作熵
- 画面变化
- 有实际画面变化时的存活时间

如果动作熵 < 0.05，存活与行为奖励直接为 0。

默认权重为：

```text
[Compliance 1.0, GameScore 2.0, Behavior 0.25]
```

## 训练流程

1. 从 8 个 Montezuma 策略提示中取样；
2. 每个提示生成 `num_generations` 个代码；
3. 提取完整 Python 源码；
4. 静态检查并限制运行时间；
5. 在固定种子上执行真实 Montezuma，获得原始未裁剪分数；
6. 计算三类奖励并由 GRPO 做组内归一化；
7. 只训练 Qwen 的 LoRA adapter。

## 硬件建议

### Linux NVIDIA GPU

推荐作为正式训练：

```bash
./scripts/train_code_grpo.sh configs/grpo_qwen25_1_5b_cuda.json
```

- BF16、LoRA r=16
- 4 generations/组
- 每轮 2 个验证种子、最多 512 步
- 500 个训练 step

### 当前 16GB Apple Silicon Mac

`configs/grpo_qwen25_1_5b_mps.json` 使用：

- FP16
- LoRA r=8，仅 `q_proj` 和 `v_proj`
- 2 generations/组
- 每轮 1 个种子、最多 256 步
- 20 个训练 step 的试跑预算

Mac 16GB 只适合验证链路和小步数试跑；1.5B GRPO 的稳定训练仍建议在 NVIDIA GPU 上进行。

## 启动前检查

```bash
./scripts/validate_code_grpo.sh
```

该命令不会下载模型，只用四条样本代码检查：

- 多样化可执行代码；
- 固定 NOOP；
- 非法 `os` 导入；
- Python 语法错误。

## 防止奖励作弊

- 禁止随机数策略，所有评估固定随机种子；
- 禁止文件、网络、子进程、`eval`、`exec` 和私有属性；
- 代码有墙钟超时；
- 固定 NOOP 不得获得行为/存活奖励；
- 最终验收使用训练未使用过的独立种子和更长步数；
- 同时报告合规率、正分率、目标分通过率和平均存活步数，不能只看总分。
