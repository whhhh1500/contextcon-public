# ContextCon HotpotQA A/B 小规模基准结果

- 数据集：HotpotQA distractor dev，固定 seed=0 抽 0 题（HF `hotpotqa/hotpot_qa` validation parquet）。
- 模型：本地 CPU `Qwen2.5-1.5B-Instruct-Q4_K_M`，temperature=0。未调用任何付费 LLM API。
- Arm A：planner / researcher / answerer 每步都能看到全部 10 段 context 和上游全文。
- Arm B：同一批段落上传到 Meko KB；智能体只看到 knowledgebase_search / memory_search 的 top-k。

| 指标 | Arm A（无 Meko） | Arm B（有 Meko） | 相对变化 |
|---|---:|---:|---:|
| EM | 0.0% | 60.0% | +60.0 pp |
| F1 | 0.0% | 79.0% | +79.0 pp |
| Supporting-fact EM | 0.0% | 0.0% | +0.0 pp |
| Supporting-fact F1 | 0.0% | 41.3% | +41.3 pp |
| 题均 input tokens | 0.0 | 1953.8 |  |
| 题均 output tokens | 0.0 | 211.2 |  |
| 题均 total tokens | 0.0 | 2165.0 |  |
| 题均墙钟（秒） | 0.0 | 25.4 |  |

A 合计 tokens 0，B 合计 10825。
B 的检索返回未计入 LLM tokens（按 BUILD_BRIEF，检索字符应另行报告）。

