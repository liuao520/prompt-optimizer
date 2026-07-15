# Classification Example

This example optimizes a prompt for customer-service message classification.

Run Option A, no dataset:

```bash
python -m promptopt enhance "我想让 AI 判断客服消息属于退款、投诉、咨询、其他，只输出类别"
```

Run Option B, with dataset:

```bash
python -m promptopt run \
  --prompt prompts/classifier_base.md \
  --train data/classifier_train.jsonl \
  --valid data/classifier_valid.jsonl \
  --rounds 2
```

Use a real OpenAI-compatible model by setting `OPENAI_API_KEY` and adding `--llm`.

