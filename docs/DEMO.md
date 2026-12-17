# 项目运行视频 DEMO 脚本（≤ 1 分钟）

## 录制前准备

1. `.env` 中已填入可用的 `DEEPSEEK_API_KEY`（**录屏时不要打开 `.env`，不要展示 Key**）。
2. 建议预演一次：下面 3 个示例问题来自 test 集且已经验证回答正确（结果见
   `outputs/results/full-test-50/`），若 `outputs/cache/llm/` 缓存仍在，每题 1 秒内返回；
   缓存被清空时每题约 2–3 秒（实时调用 DeepSeek）。
3. 打开两个终端，布局建议：左半边浏览器（Streamlit），右半边终端（FastAPI 日志）。
   浏览器缩放 100%，把窗口高度留给结果区。

```bash
# 终端 1：后端
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

# 终端 2：前端
streamlit run app/streamlit_app.py
# 浏览器打开 http://localhost:8501
```

> 没有 API Key 也可以演示离线模式：`QA_USE_LLM=0 python -m uvicorn app.api:app --port 8000`
> （仅启发式检索 + Top-1 路径终点作答，3-hop 效果会明显变差）。

## 录屏分镜（约 55 秒）

| 时间 | 画面与操作 | 讲解要点（可选旁白/字幕） |
|---|---|---|
| 0:00–0:07 | 展示两个终端已启动，切到浏览器首页；侧边栏显示后端地址、跳数选择、`/health` 状态：模式 `llm`、实体 43,234、三元组 134,741、作答器 `hybrid_full` | “系统由 FastAPI 后端和 Streamlit 前端组成，后端加载 MetaQA 知识图谱并对接 DeepSeek，前端负责交互与子图可视化。” |
| 0:07–0:20 | 侧边栏 hop 选 **1**，输入框输入 `what movies was Marianne Faithfull an actor in`，点击“开始推理”。展示：答案 **Irina Palm / The Girl on the Motorcycle / Hamlet**，置信度 1.00，Top-k 路径表格（含得分与来源 astar/mcts/ga），证据编号 | “1-hop 问题：混合搜索先让大模型给 18 个关系打分，再由 A*、MCTS 找候选路径、遗传算法精化，最后融合重排并只依据证据路径作答。” |
| 0:20–0:35 | hop 选 **2**，输入 `the films written by Moisés Kaufman were in which genres`，点击“开始推理”。展示答案 **Drama / Crime**、置信度 1.00、Top-k 路径与“搜索 trace”区（`prior_guide: LLMGuide`、A*/MCTS/GA 统计、`calls: 3`） | “2-hop 问题：可以看到每题 3 次大模型调用（关系先验、路径重排、作答），每条候选路径都保留了来源和分数，全程可解释。” |
| 0:35–0:47 | hop 选 **3**，输入 `the movies that share directors with the movie Sheitan were in which genres`，点击“开始推理”。展示答案 **Drama** 及路径链（电影 → 导演 ← 电影 → 类型，注意 `<-relation-` 的逆向箭头） | “3-hop 问题：知识库以电影为主体，人物节点要沿反向边遍历，路径里用 `<-` 标注方向；低置信度时系统会选择拒答而不是编造答案。” |
| 0:47–0:55 | 在页面下方/侧边栏的子图区域输入 `Sheitan`（或点击示例）展示 pyvis 知识子图；最后切一下 `docs/paper/course_paper.docx` 或 `docs/paper/tables.md` 的结果表 | “前端还可以可视化实体邻域子图；论文完成了与直接作答、全量枚举基线及消融的对比实验。” |

## 备用方案

- 若某个问题现场返回值与脚本不一致（例如缓存被清且模型输出波动）：**不要停顿解释**，
  直接用侧边栏“加载示例问题”选择同跳数的问题重新演示（示例来自 test 集，离线/在线都能返回）。
- 若终端 1 端口 8000 被占用：换 `--port 8010`，并在前端侧边栏把后端地址改为
  `http://127.0.0.1:8010`。
- 若录屏软件无法同时录两个窗口：只录浏览器画面，终端日志可不出现（`/health` 状态在侧边栏可见）。
- 也可以用命令行验证后端（可不录）：

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/api/qa -H "Content-Type: application/json" \
  -d '{"question": "what movies was Marianne Faithfull an actor in", "hop": 1}'
```

## 录屏后检查清单

- [ ] 视频时长 ≤ 60 秒
- [ ] 画面中出现：系统界面、至少 2 个问答示例（含多跳）、Top-k 证据路径或子图
- [ ] 未出现 `.env` 或 API Key
- [ ] 视频文件命名清晰（如 `学号_姓名_demo.mp4`）
