import os
from typing import Any
from rich import print as rprint

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from openai import OpenAI
from pymilvus import MilvusClient, MilvusException

load_dotenv(override=True)

EMBEDDING_MODEL_API_KEY = os.getenv("EMBEDDING_MODEL_API_KEY")
EMBEDDING_MODEL_BASE_URL = os.getenv("EMBEDDING_MODEL_BASE_URL")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_kb")
DB_NAME=os.getenv("DB_NAME")

MILVUS_URL=os.getenv("MILVUS_URL")

_dimension_str = os.getenv("EMBEDDING_DIMENSIONS")
DIMENSION = int(_dimension_str) if _dimension_str else None



#  collection_name / dimension / metric_type 是 create_collection 的参数，不是构造参数

try:
    client = MilvusClient(
        uri=MILVUS_URL,
        db_name=DB_NAME,
    )
except MilvusException as e:
    raise RuntimeError(f"Milvus 服务器未连接：{e}")

databases_name = client.list_databases()
if DB_NAME not in databases_name:
    raise RuntimeError(f"未知的数据库{DB_NAME}")

if not client.has_collection(COLLECTION_NAME):
    raise RuntimeError(f"collection '{COLLECTION_NAME}' 不存在，请先插入数据")

mcp = FastMCP("rag_search")
_client = OpenAI(
    base_url=EMBEDDING_MODEL_BASE_URL,
    api_key=EMBEDDING_MODEL_API_KEY,
)


@mcp.tool()
def get_the_rag_text(query: str, limit: int = 5) -> list[dict]:
    """
    获取指定rag数据库中的知识，目前数据库中只有langchain1.2相关的知识

    Args:
        query: 需要进行查询的问题（会向量化后在rag库中进行查询）
        limit: 查询最多返回个数，默认为5

    Returns:
        返回值为list包装的相关结果 id:数据库中的主键 distance：相关程度
    """
    embedding_list = _turn_str_into_embedding(query)
    response = search_rag_text(embedding_list, limit)
    return response



def _turn_str_into_embedding(query: str) -> list[float]:
    response =None
    try:
        response = _client.embeddings.create(
            dimensions=DIMENSION,
            input=query,
            model=EMBEDDING_MODEL_NAME,
        )
    except MilvusException as e:
        raise RuntimeError(f"embedding模型{EMBEDDING_MODEL_NAME}未连接：{e}")

    return response.data[0].embedding


def search_rag_text(embedding: list[float], limit: int = 5)->list[dict]:
    response =  client.search(
        collection_name=COLLECTION_NAME,
        data=[embedding],
        limit=limit,
        output_fields=["text"],
    )
    return response[0]

if __name__ == "__main__":
    mcp.run(transport="stdio")