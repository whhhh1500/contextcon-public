# ContextCon HotpotQA A/B 小规模基准结果

- 数据集：HotpotQA distractor dev，固定 seed=0 抽 50 题（HF `hotpotqa/hotpot_qa` validation parquet）。
- 模型：本地 CPU `Qwen2.5-1.5B-Instruct-Q4_K_M`，temperature=0。未调用任何付费 LLM API。
- Arm A：planner / researcher / answerer 每步都能看到全部 10 段 context 和上游全文。
- Arm B：同一批段落上传到 Meko KB；智能体只看到 knowledgebase_search / memory_search 的 top-k。

| 指标 | Arm A（无 Meko） | Arm B（有 Meko） | 相对变化 |
|---|---:|---:|---:|
| EM | 42.0% | 40.0% | -2.0 pp |
| F1 | 51.7% | 49.4% | -2.2 pp |
| Supporting-fact EM | 0.0% | 0.0% | +0.0 pp |
| Supporting-fact F1 | 10.1% | 2.0% | -8.1 pp |
| 题均 input tokens | 5071.8 | 2570.5 | -49.3% |
| 题均 output tokens | 227.1 | 329.1 | +44.9% |
| 题均 total tokens | 5298.9 | 2899.6 | -45.3% |
| 题均墙钟（秒） | 45.9 | 38.8 | -15.4% |

A 合计 tokens 264947，B 合计 144979。
B 的检索返回未计入 LLM tokens（按 BUILD_BRIEF，检索字符应另行报告）。

补充（配对 50 题，单次，无 bootstrap CI）：

- F1：B 优于 A 11 题，持平 24 题，劣于 A 15 题。EM：A 独对 8 题，B 独对 7 题。
- B 的 LLM total tokens 低于 A 的有 46/50 题。
- B 检索返回（planner/researcher/memory 三段拼接）题均 6902 字符，合计 345105 字符，未计入上表 LLM tokens。
- B 有 1 题（`5ac51a055542994611c8b390`）出现 3 次 `knowledgebase_search` JSON 解析失败（响应被截断），其余 Meko 调用成功；无 memory 回退。
- Supporting-fact 两端都很弱（A 10.1% / B 2.0%，EM 均为 0），1.5B 本地模型很难抄准段落标题和句号。B 更弱是因为 answerer 看不到全文编号句子。
- 质量未达到「不差于 A（95% CI）」的设计标准，只是小规模单次对照。不是参赛提交结果。
