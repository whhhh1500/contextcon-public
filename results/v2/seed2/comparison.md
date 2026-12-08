# ContextCon HotpotQA A/B 小规模基准结果

- 数据集：HotpotQA distractor dev，固定 seed=0 抽 50 题（HF `hotpotqa/hotpot_qa` validation parquet）。
- 模型：本地 CPU `Qwen2.5-1.5B-Instruct-Q4_K_M`，temperature=0。未调用任何付费 LLM API。
- Arm A：planner / researcher / answerer 每步都能看到全部 10 段 context 和上游全文。
- Arm B：同一批段落上传到 Meko KB；智能体只看到 knowledgebase_search / memory_search 的 top-k。

| 指标 | Arm A（无 Meko） | Arm B（有 Meko） | 相对变化 |
|---|---:|---:|---:|
| EM | 42.0% | 32.0% | -10.0 pp |
| F1 | 51.7% | 43.2% | -8.5 pp |
| Supporting-fact EM | 0.0% | 4.0% | +4.0 pp |
| Supporting-fact F1 | 10.1% | 24.4% | +14.4 pp |
| 题均 input tokens | 5071.8 | 2018.7 | -60.2% |
| 题均 output tokens | 227.1 | 231.6 | +2.0% |
| 题均 total tokens | 5298.9 | 2250.3 | -57.5% |
| 题均墙钟（秒） | 45.9 | 103.3 | +125.0% |

A 合计 tokens 264947，B 合计 112516。
B 的检索返回未计入 LLM tokens（按 BUILD_BRIEF，检索字符应另行报告）。

