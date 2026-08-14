import os
from typing import Any

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from openai import OpenAI

load_dotenv(override=True)

EMBEDDING_MODEL_API_KEY = os.getenv("EMBEDDING_MODEL_API_KEY")
EMBEDDING_MODEL_BASE_URL = os.getenv("EMBEDDING_MODEL_BASE_URL")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")

_dimension_str = os.getenv("EMBEDDING_DIMENSIONS")
DIMENSION = int(_dimension_str) if _dimension_str else None

mcp = FastMCP("rag_search")
_client = OpenAI(
    base_url=EMBEDDING_MODEL_BASE_URL,
    api_key=EMBEDDING_MODEL_API_KEY,
)


@mcp.tool()
def get_the_rag_text(query: str, limit: int = 5) -> list[Any]:
    """
    获取指定rag数据库中的知识

    Args:
        query:需要进行查询的问题（会向量化后在rag库中进行查询）
        limit:查询最多返回个数，默认为5

    Returns:返回值为list包装的相关结果
    """
    ...  # 占位，向量存储/检索后续实现


def _turn_str_into_embedding(query: str) -> list[float]:
    response = _client.embeddings.create(
        dimensions=DIMENSION,
        input=query,
        model=EMBEDDING_MODEL_NAME,
    )
    return response.data[0].embedding



v = _turn_str_into_embedding("你好")
print(v)
