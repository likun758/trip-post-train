"""高德开放平台 Web 服务的请求封装。

统一在这里注入 API key，并保证任何报错信息里都不含 key，
避免 key 经由工具返回值写进模型上下文和训练数据。
"""

import os
from typing import Any

import httpx

class AMapRequestError(Exception):
    """不含 API key 的请求异常。"""


async def amap_get(url: str, params: dict[str, Any], timeout: float = 15.0) -> dict:
    """GET 高德接口。`params` 不要包含 key，由本函数注入。"""
    # 调用时再读取，确保调用方的 load_dotenv() 已生效。
    api_key = os.environ.get("AMAP_MAPS_API_KEY", "")
    if not api_key:
        raise AMapRequestError("AMAP_MAPS_API_KEY is not set.")

    query = {"key": api_key, **params}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url, params=query)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as exc:
        # 原始异常信息包含带 key 的完整 URL，这里只保留状态码。
        raise AMapRequestError(
            f"AMap HTTP {exc.response.status_code} for {url}"
        ) from None
    except httpx.HTTPError as exc:
        raise AMapRequestError(
            f"AMap request failed for {url}: {type(exc).__name__}"
        ) from None
