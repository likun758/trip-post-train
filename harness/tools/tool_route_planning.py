import asyncio
from dotenv import load_dotenv

from utils.amap import amap_get
from utils.markdown import json2md
from utils.text import truncate_text
from qwen_agent.tools.base import BaseTool, register_tool

# 加载环境变量
load_dotenv(override=True)



async def reverse_geocode(location: str):
    url = "https://restapi.amap.com/v3/geocode/regeo"
    params = {"location": location}

    return await amap_get(url, params)


async def get_citycode(location: str):
    result = await reverse_geocode(location)

    try:
        citycode = result["regeocode"]["addressComponent"]["citycode"]
    except (KeyError, TypeError):
        citycode = None

    return citycode


async def driving_direction(
    origin: str, destination: str, waypoints: str | None = None
):
    url = "https://restapi.amap.com/v5/direction/driving"
    params = {"origin": origin, "destination": destination}

    if waypoints:
        params["waypoints"] = waypoints

    return await amap_get(url, params)


async def walking_direction(origin: str, destination: str):
    url = "https://restapi.amap.com/v5/direction/walking"
    params = {"origin": origin, "destination": destination}

    return await amap_get(url, params)


async def bicycling_direction(origin: str, destination: str):
    url = "https://restapi.amap.com/v5/direction/bicycling"
    params = {"origin": origin, "destination": destination}

    return await amap_get(url, params)


async def electrobike_direction(origin: str, destination: str):
    url = "https://restapi.amap.com/v5/direction/electrobike"
    params = {"origin": origin, "destination": destination}

    return await amap_get(url, params)


async def transit_direction(origin: str, destination: str):
    url = "https://restapi.amap.com/v5/direction/transit/integrated"

    citycode_origin, citycode_destination = await asyncio.gather(
        get_citycode(origin), get_citycode(destination)
    )

    if not citycode_origin:
        return f"City not found for transit origin for {origin} and {destination}."

    if not citycode_destination:
        return f"City not found for transit destination for {origin} and {destination}."

    params = {
        "origin": origin,
        "destination": destination,
        "city1": citycode_origin,
        "city2": citycode_destination,
    }

    return await amap_get(url, params)


@register_tool("route_planning", allow_overwrite=True)
class RoutePlanning(BaseTool):
    name = "route_planning"
    description = "路线规划：驾车/步行/骑行/电动车/公交。"
    parameters = {
        "type": "object",
        "properties": {
            "origin": {
                "type": "string",
                "description": "起点经纬度，经度在前，格式 lng,lat"
            },
            "destination": {
                "type": "string",
                "description": "终点经纬度，经度在前，格式 lng,lat"
            },
            "mode": {
                "type": "string",
                "enum": ["driving", "walking", "bicycling", "electrobike", "transit"],
                "description": "路线类型，默认 driving"
            },
            "waypoints": {
                "type": "string",
                "description": "途经点，多个点以 ; 分隔，每点格式 lng,lat"
            },
        },
        "required": ["origin", "destination"]
    }


    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)


    async def call(self, params: dict, **kwargs) -> str:  # type: ignore[override]
        try:
            origin = params["origin"]
            destination = params["destination"]
            mode = params.get("mode", "driving")
            waypoints = params.get("waypoints")
        except Exception:
            return "[RoutePlanning] Invalid request format: Input must be a JSON object containing 'origin' and 'destination' field"

        if mode == "driving":
            result = await driving_direction(origin, destination, waypoints=waypoints)
        elif mode == "walking":
            result = await walking_direction(origin, destination)
        elif mode == "bicycling":
            result = await bicycling_direction(origin, destination)
        elif mode == "electrobike":
            result = await electrobike_direction(origin, destination)
        elif mode == "transit":
            result = await transit_direction(origin, destination)
        else:
            return (
                f"[RoutePlanning] Invalid mode `{mode}`, "
                "must be one of: driving, walking, bicycling, electrobike, transit"
            )

        # transit 在城市编码解析失败时返回的是错误描述字符串。
        if isinstance(result, str):
            return result

        if result.get("status") != "1":
            msg = result.get("info", "unknown error")
            raise Exception(f"API response error: {msg}")

        route = result.get("route")
        if not route:
            raise Exception(f"No route available for {params}.")

        return truncate_text(json2md(route))


if __name__ == "__main__":
    search = RoutePlanning()
    params = {"origin": "104.06,30.67", "destination": "108.93,34.27", "mode": "driving", "waypoints": "105.84,32.44"}
    res = asyncio.run(search.call(params))
    print(res)
