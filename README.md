# Prompt Optimizer

This project has two modes.

## Option A: Prompt Enhancement

Use this when you only have a natural-language goal and no dataset.

Input:

- Raw task description

Output:

- A structured prompt with role, task, constraints, output format, and quality checks

Command:

```bash
python -m promptopt enhance "我想让 AI 帮我写小红书母婴产品文案，语气自然，不像广告"
```

This mode is useful, but it cannot prove the new prompt is better.

准备材料：

- 一句话或一段自然语言需求
- 可选：目标模型、输出格式、受众、风格、限制条件

适合：

- 你刚开始设计任务
- 没有标准答案
- 只是希望 prompt 更清晰、更结构化

不适合：

- 需要证明准确率提升
- 需要批量回归测试
- 需要保证 JSON、分类、抽取稳定性

## Option B: Evaluation-Driven Optimization

Use this when you need stable, measurable improvement.

Input:

- Baseline prompt
- Training examples
- Validation examples
- Optional holdout examples
- Scoring rule

Current supported scoring:

- Exact match for string labels
- Field-level match for JSON objects

Dataset format:

```jsonl
{"input":"我买错了，这个订单能不能退？","expected":"退款"}
{"input":"发票文本...","expected":{"amount":"128.00","date":"2026-05-01"}}
```

Command:

```bash
python -m promptopt run \
  --prompt prompts/classifier_base.md \
  --train data/classifier_train.jsonl \
  --valid data/classifier_valid.jsonl \
  --rounds 2
```

Output:

- `runs/<timestamp>/best_prompt.md`
- `runs/<timestamp>/report.json`
- Round-by-round evaluation files

## Algorithm Design

The implementation combines ideas from:

- Prompt enhancement workflow similar to prompt-engineering skills and framework routing
- OPRO-style history-aware candidate generation
- ProTeGi-style failure analysis and textual-gradient edits
- PromptBreeder-style mutation and compression
- GEPA-style multi-objective/Pareto selection
- MIPRO-style separation between instruction and examples, planned for few-shot selection

The stable path is Option B: data plus metrics plus validation.

准备材料：

- `prompt`: 原始提示词
- `train.jsonl`: 用来搜索和生成改进方向
- `valid.jsonl`: 用来选择最终候选
- `holdout.jsonl`: 可选，只在最后验收，避免过拟合
- `expected`: 每条样本的标准答案，或后续接入 judge 评分规则

适合：

- 分类
- 信息抽取
- 结构化 JSON 输出
- 代码生成加测试用例
- 有明确评价标准的业务任务

输入输出：

```text
输入：
  原始 prompt
  样本 input
  样本 expected
  优化轮数

输出：
  最佳 prompt
  baseline 分数
  valid / holdout 分数
  每轮候选 prompt 的评测记录
  失败样本明细
```
