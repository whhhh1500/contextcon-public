# ContextCon HotpotQA A/B 小规模基准结果

- 数据集：HotpotQA distractor dev，固定 seed=0 抽 50 题（HF `hotpotqa/hotpot_qa` validation parquet）。
- 模型：本地 CPU `Qwen2.5-1.5B-Instruct-Q4_K_M`，temperature=0。未调用任何付费 LLM API。
- Arm A：planner / researcher / answerer 每步都能看到全部 10 段 context 和上游全文。
- Arm B：同一批段落上传到 Meko KB；智能体只看到 knowledgebase_search / memory_search 的 top-k。

| 指标 | Arm A（无 Meko） | Arm B（有 Meko） | 相对变化 |
|---|---:|---:|---:|
| EM | 52.0% | 44.0% | -8.0 pp |
| F1 | 62.1% | 52.9% | -9.2 pp |
| Supporting-fact EM | 0.0% | 2.0% | +2.0 pp |
| Supporting-fact F1 | 17.1% | 23.7% | +6.6 pp |
| 题均 input tokens | 5077.9 | 1813.4 | -64.3% |
| 题均 output tokens | 228.8 | 233.6 | +2.1% |
| 题均 total tokens | 5306.7 | 2047.0 | -61.4% |
| 题均墙钟（秒） | 76.6 | 135.6 | +77.0% |

A 合计 tokens 265333，B 合计 102348。
B 的检索返回未计入 LLM tokens（按 BUILD_BRIEF，检索字符应另行报告）。

