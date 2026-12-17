# 基于混合路径搜索与大模型语义引导的知识图谱多跳问答系统

《人工智能》选修课期末课程论文项目（知识表示与知识推理方向）。

**研究问题**：知识图谱多跳问答中，纯符号搜索缺乏语义判断、纯大模型易产生幻觉。本项目构建
“经典启发式搜索（A*/MCTS）+ 遗传算法优化 + 大模型语义引导”的混合路径搜索框架，配合小样本校准与
对比式检索增强，并在 MetaQA 数据集上做对比实验与消融分析，最终实现一个可演示的问答系统
（FastAPI 后端 + Streamlit 前端）。

## 环境准备

```bash
# 1. 创建虚拟环境（可选但推荐）
python -m venv .venv
.venv\Scripts\activate        # Windows (Git Bash: source .venv/Scripts/activate)

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置 DeepSeek API Key
copy .env.example .env        # 然后把 .env 里的 DEEPSEEK_API_KEY 换成真实 key
```
`.env` 已写入 `.gitignore`，**不要提交到 GitHub**。没有 API Key 时实验脚本会报错退出，
但 Web 系统会自动以离线模式运行（仅启发式检索，不调用大模型）。

## 数据准备（MetaQA）

```bash
python scripts/download_metaqa.py
```
下载内容：`data/metaqa/kb.txt`（43,234 个实体、134,741 条三元组）以及 `1-hop`、`2-hop`、`3-hop`
的 vanilla `qa_{train,dev,test}.txt`。数据目录 `data/` 已被 `.gitignore` 忽略。

## 运行实验

```bash
# 离线单元测试（共 13 个用例，不需要 API Key）
python tests/test_core.py
python tests/test_search.py
python tests/test_p3.py

# 验证流程（不发 API 请求）
python scripts/run_baseline.py --method direct_llm --dry-run

# 一键跑完整套实验（基线 / 校准 / 混合 / 完整方法 / 4 组消融）
bash scripts/run_experiments.sh

# 汇总实验表格 -> docs/paper/tables.md，并生成论文图表 -> docs/paper/figures/
python scripts/summarize_results.py
python scripts/make_figures.py

# 实时（无缓存）时延抽样 -> docs/paper/timing_live.md，并更新论文表格/图/Word
python scripts/time_live.py --limit 5
python scripts/make_docx.py
```

分步命令：

```bash
# 基线 1：直接问大模型（无图谱）
python scripts/run_baseline.py --method direct_llm --hops 1 2 3 --limit 50

# 基线 2：枚举 k 跳路径 + 证据约束作答
python scripts/run_baseline.py --method kg_rag --hops 1 2 3 --limit 50

# 小样本校准（dev 50 题 -> 每跳 16 题，共 48 题；写出 outputs/calibration.json）
python scripts/calibrate.py --size 50 --seed 42 --workers 4

# 混合搜索方法：A* + MCTS + 遗传算法 + DeepSeek 语义引导
python scripts/run_hybrid.py --hops 1 2 3 --limit 50

# 完整方法：校准 + 对比式检索增强（论文中的 Ours）
python scripts/run_hybrid.py --hops 1 2 3 --limit 50 \
  --calibration outputs/calibration.json --contrastive --run-name full-test-50

# 消融：关闭某个组件（可组合）
python scripts/run_hybrid.py --no-ga --no-mcts --limit 50 --run-name ablation-noGA-noMCTS
python scripts/run_hybrid.py --no-llm-prior --no-llm-rerank --limit 50 --run-name ablation-noLLM
python scripts/run_hybrid.py --calibration outputs/calibration.json --limit 50 --run-name ablation-calibrated
python scripts/run_hybrid.py --contrastive --limit 50 --run-name ablation-contrastive

# 离线验证（不发 API 请求，仅启发式打分）
python scripts/run_hybrid.py --dry-run --hops 1 2 3 --limit 20
```

结果保存在 `outputs/results/<run_name>/{summary.json,summary.csv,<hop>-hop.jsonl}`，
LLM 响应按请求内容哈希缓存在 `outputs/cache/llm/`，用量记录在 `outputs/llm_usage.jsonl`。
实验脚本默认 `--workers 4` 并发请求、每题打印进度并逐条写入 jsonl；若中途中断，重跑同一命令会直接命中缓存。
可加 `--workers 1` 串行执行，或 `--quiet` 关闭进度输出。

## 启动 Web 系统

```bash
# 终端 1：启动 FastAPI 后端（默认读取 .env 中的 Key，使用 LLM + 校准）
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

# 终端 2：启动 Streamlit 前端（浏览器打开 http://localhost:8501）
streamlit run app/streamlit_app.py
```

- `GET  /health`：模式（llm/offline）、模型、实体/三元组数量
- `GET  /api/examples?hop=1&limit=8`：示例问题
- `POST /api/qa`：`{"question": "...", "hop": 2}`，返回答案、置信度、是否拒答、证据、Top-k 路径、trace
- `GET  /api/kg/subgraph?entity=Sheitan&hops=1`：实体邻域子图（前端用 pyvis 可视化）
- 环境变量：`QA_USE_LLM=0` 强制离线模式（不调用 DeepSeek）；`QA_CALIBRATION=outputs/calibration.json` 指定校准文件
- Linux/macOS（Git Bash）也可用 `QA_USE_LLM=0 python -m uvicorn app.api:app --port 8000` 启动离线版

演示脚本见 [docs/DEMO.md](docs/DEMO.md)（≤1 分钟录屏用，含 3 个已验证正确的示例问题）。

## 实验结果摘要（MetaQA test，每跳 50 题，seed=42）

| 方法 | Hits@1 (1/2/3-hop) | Hits@1 平均 | F1 平均 | 答错率 | 证据缺失率 | LLM 调用/题 |
|---|---|---:|---:|---:|---:|---:|
| Direct LLM | 0.540 / 0.240 / 0.480 | 0.420 | 0.309 | 0.433 | 0.853 | 1.00 |
| KG-RAG | 0.940 / 0.980 / 0.940 | 0.953 | 0.916 | 0.033 | 0.033 | 1.00 |
| Hybrid | 0.940 / 0.980 / 0.800 | 0.907 | 0.768 | 0.020 | 0.013 | 3.00 |
| Ours（校准 + 对比式） | 0.940 / 1.000 / 0.760 | 0.900 | 0.770 | 0.033 | 0.013 | 2.95 |

结论摘要：大模型语义引导是最关键组件（去掉后平均 Hits@1 0.907 → 0.753）；KG-RAG 全量枚举在
该小规模知识库上 Hits@1 最高，但每题约 4,947 tokens，本文方法约 1,857–2,091 tokens；完整方法将
2-hop 提升到 1.000，但校准阈值带来 3-hop 过度拒答（0.760）。详细分析与误差案例见论文。
实时（无缓存）时延抽样见 `docs/paper/timing_live.md`（Hybrid/Ours 每题 1.9–3.3 s，基线 0.4–1.3 s）。

## 论文与提交材料

- 论文（Markdown）：`docs/paper/course_paper.md`
- 论文（Word，含封面、图表）：`docs/paper/course_paper.docx` —— 由 `python scripts/make_docx.py` 生成，
  提交前请在封面填写 专业 / 姓名 / 学号 / Github 网址 / 提交日期，并把论文末尾和参考文献后的
  `[GitHub 仓库地址待填写]` 替换为真实仓库地址
- 自动生成的结果表：`docs/paper/tables.md`；图表：`docs/paper/figures/fig_*.png`
- 演示脚本：`docs/DEMO.md`
- 提交命名：`学号_姓名_论文名.doc/PDF`（可在 Word 中另存为 PDF）

## 目录结构

```
├── config.json               # 全局配置（模型、路径、搜索超参数、校准配置）
├── requirements.txt
├── .env.example              # 环境变量样例（复制为 .env）
├── data/metaqa/              # MetaQA 数据（下载后生成，不入库）
├── app/
│   ├── service.py            # QAService：实体识别、检索、作答、子图
│   ├── api.py                # FastAPI 后端
│   └── streamlit_app.py      # Streamlit 前端 + pyvis 可视化
├── src/
│   ├── config.py             # 配置与 .env 读取、控制台编码修正
│   ├── llm/                  # DeepSeek 客户端（缓存/重试/用量）、5 套 prompt 模板
│   ├── kg/                   # MetaQA 图索引（双向）、路径枚举
│   ├── eval/                 # 指标、并发 runner、结果汇总辅助
│   ├── search/               # 混合搜索：features / guide / astar / mcts / ga / hybrid / calibration
│   └── pipeline.py           # 5 种 answerer：direct / kg_rag / hybrid / calibrated_contrastive / search_only
├── scripts/
│   ├── download_metaqa.py    # 下载 MetaQA
│   ├── run_baseline.py       # 运行基线实验
│   ├── run_hybrid.py         # 运行混合搜索方法、完整方法与消融
│   ├── calibrate.py          # 小样本校准
│   ├── run_experiments.sh    # 一键完整实验
│   ├── summarize_results.py  # 生成 docs/paper/tables.md
│   ├── make_figures.py       # 生成 docs/paper/figures/*.png
│   ├── time_live.py          # 无缓存实时时延抽样
│   └── make_docx.py          # Markdown -> Word 论文
├── tests/                    # test_core.py / test_search.py / test_p3.py（13 个离线用例）
├── docs/                     # 论文、图表、DEMO 脚本
└── outputs/                  # 实验结果、校准结果、LLM 缓存（不入库）
```

## 进度

- [x] P0：项目骨架、DeepSeek 客户端与缓存、MetaQA 加载、评测 runner、两个基线
- [x] P2：A* / MCTS / 遗传算法混合路径搜索与大模型语义引导
- [x] P3：小样本特征校准、对比式检索增强与幻觉抑制
- [x] P4：FastAPI + Streamlit 系统与离线模式
- [x] P5：完整实验与消融、图表、论文（md + docx）、DEMO 脚本

## 数据来源

MetaQA: Yuyu Zhang et al., *Variational Reasoning for Question Answering with Knowledge Graph*, AAAI 2018.
原始发布页 <https://github.com/yuyuz/MetaQA>；本项目数据由镜像仓库
<https://github.com/fil2405/multi-hop-kgqa-pra> 下载。
