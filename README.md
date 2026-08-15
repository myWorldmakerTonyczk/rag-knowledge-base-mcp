# rag-knowledge-base-mcp

基于 MCP（Model Context Protocol）的 RAG 知识库检索服务，对外暴露一个检索工具 `get_the_rag_text`。

## 功能

- 注册为 MCP server `rag_search`。
- 工具 `get_the_rag_text(query, limit)`：把查询向量化后在 Milvus 中检索，返回相关文本片段（含 `id`、`distance`、`text`）。

## 前置条件

- Milvus 服务已启动，且数据库、集合已存在（数据由 [transferm_to_Milvus](https://github.com/myWorldmakerTonyczk/transferm_to_Milvus) 写入）。
- 依赖已安装。

启动时会连接 Milvus 并校验数据库与集合是否存在，任一不满足会直接报错。

## 目录结构

```
rag_knowledge_base/
├── src/
│   └── rag_search.py   # MCP server + 检索逻辑
├── .env.example        # 环境变量模板（脱敏）
└── requirements.txt
```

## 环境准备

1. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
2. 复制 `.env.example` 为 `.env`，按下方说明填入配置。

## 配置（.env）

| 变量 | 说明 |
|---|---|
| `EMBEDDING_MODEL_API_KEY` | DashScope API key |
| `EMBEDDING_MODEL_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `EMBEDDING_MODEL_NAME` | `text-embedding-v4` |
| `EMBEDDING_DIMENSIONS` | 2048 |
| `MILVUS_URL` / `DB_NAME` / `COLLECTION_NAME` | Milvus 连接信息 |

## 运行

以 stdio 模式运行（通常由 MCP 客户端启动）：

```bash
python src/rag_search.py
```

在 Claude Code 等 MCP 客户端中配置后即可通过工具调用。
