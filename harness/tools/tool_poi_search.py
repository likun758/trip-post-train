import asyncio
import os
from dotenv import load_dotenv

from utils.amap import amap_get
from utils.markdown import json2md
from utils.text import truncate_text
from qwen_agent.tools.base import BaseTool, register_tool

# 加载环境变量
load_dotenv(override=True)

MAX_POI_RESULTS = int(os.environ.get("MAX_POI_RESULTS", 3))


@register_tool("poi_search", allow_overwrite=True)
class POISearch(BaseTool):
    name = "poi_search"
    description = "按文本搜索地点，返回地址、经纬度、商业信息。"
    parameters = {
        "type": "object",
        "properties": {
            "address": {
                "type": "string",
                "description": "待检索地点文本（单个地址，<=80字符）"
            },
            "region": {
                "type": "string",
                "description": "可选，城市级区域（中文）"
            }
        },
        "required": ["address"]
    }


    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)


    async def call(self, params: dict, **kwargs) -> str:  # type: ignore[override]
        try:
            address = params["address"]
            region = params.get("region", None)
        except Exception:
            return "[POISearch] Invalid request format: Input must be a JSON object containing 'address' field"

        url = "https://restapi.amap.com/v5/place/text"
        params = {
            "keywords": address,
            "page_size": MAX_POI_RESULTS, 
            "show_fields": "business",
        }
        if region:
            params["region"] = region

        result = await amap_get(url, params)

        if result.get("status") != "1":
            msg = result.get("info", "unknown error")
            raise Exception(f"API response error: {msg}")

        pois = result.get("pois")
        if not pois:
            raise Exception("No POI data available.")

        return truncate_text(json2md(pois))


if __name__ == "__main__":
    search = POISearch()
    params = {"address": "春熙路", "region": "成都市"}
    res = asyncio.run(search.call(params))
    print(res)
