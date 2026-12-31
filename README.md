# 知证 ZHI·TRACE：跨语言知识图谱可信推理系统

《人工智能》期末课程项目。研究问题：在领域双语资源与搜索预算有限的情况下，如何获得可追踪的多跳答案，并阻断图谱中没有合法证据链的回答？

## 运行

### 方式一：离线交互（推荐）
双击 `web/离线运行演示.html`，由浏览器直接运行。无需安装、联网、API Key 或本地服务。选择任务、输入英文或中文实体、选择算法和搜索预算，点击「开始推理」。可查看候选、草稿、拒绝项、证据路径、节点扩展轨迹以及测试结果。

### 方式二：Python 前后端
需要 Python 3.9+，无需第三方包：

```bash
python3 server.py
```

本机浏览器访问 http://127.0.0.1:8765 （如需其他端口，使用 `python3 server.py --port 8766`）。

API：`GET /api/examples`，`GET /api/metrics`，`GET /api/query?q=stabbing%20stomach%20pain&kind=C&config=full&budget=18&inject=1`。

### 复现实验

```bash
python3 -m unittest -v
python3 engine.py
python3 build_offline.py
```

`engine.py` 按起始实体隔离训练/保留/测试（31/21/46题），固定随机种子，评估八种配置。重新生成 results/metrics.json、per_question.json、summary.csv 和 ga.json；最后构建离线 HTML，确保界面展示同一批实验数字。Node.js 可选，用于验证浏览器推理与 Python 无注入结果的逐题一致性。

## 文件说明

| 路径 | 内容 |
|---|---|
| data/graph.json、qa.json | 课堂实验3的中文知识图谱与98题（136节点、282三元组） |
| data/aliases.tsv | 76个查询实体的双语术语，包含索引词、支持别名和独立评测表达 |
| data/prior_ga_weights.json | 原课堂实验3权重，仅历史参考，不参与本期末评测 |
| engine.py | 双语检索、特征校准、规则约束、启发式搜索、GA、核验与评测 |
| server.py | Python HTTP JSON 服务 |
| web/index.html、offline.js | 交互页面和纯 JavaScript 离线推理 |
| build_offline.py | 生成自包含离线 HTML |
| test_engine.py | 六项自动化测试 |
| results/ | 实际评测及逐题结果 |

## 实验结论 / 边界

- 完整框架 EM 93.48%（43/46），集合 F1 94.72%，无证据答案比例 0%，平均扩展 5.26。
- 去核验配置无证据比例 18.92%。这里是人为构造的错误候选注入，不是实时 LLM；不代表真实大模型幻觉率。
- GA 未较手工权重提高成绩；校准未较双语词表改善完整框架精度；规则链基线在18节点预算内与完整框架持平。
- 正确起始实体条件下、18节点预算：BFS EM 19.57%，启发式 A* EM 100%。
- 英文查询为人工构造的领域有限资源词表。固定任务 A–E，不是开放式问答，也未在真实低资源语言语料上验证。
- 仅用于课程知识库推理研究，不能用于临床诊疗。图谱事实和题库来自原课堂实验；论文与仓库发布前请核对课堂实验数据的授权、署名与个人贡献要求。
- Python 自动化测试通过；浏览器算法与 Python 在98道无注入题上完成一致性核对。当前受限执行环境无法真实连接本机端口，HTTP 网络端到端验证需在普通用户环境补做。离线文件不依赖该端口。

## 项目仓库与复现

公开仓库：https://github.com/Timileyin400/ai-knowledge-graph-reasoning

可下载仓库源码，按上文步骤运行与评测。仓库仅包含课程研究所需的代码、数据和实验复现材料。
