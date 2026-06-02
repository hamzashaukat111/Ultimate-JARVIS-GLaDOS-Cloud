from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import logging

from loguru import logger
from mcp.server.fastmcp import FastMCP

logger.remove()
logging.getLogger().setLevel(logging.CRITICAL)

mcp = FastMCP("system_info")





def _read_temps_sysfs() -> list[dict[str, Any]]:
    readings: list[dict[str, Any]] = []
    thermal_root = Path("/sys/class/thermal")
    if thermal_root.exists():
        for zone in thermal_root.glob("thermal_zone*"):
            temp_path = zone / "temp"
            if not temp_path.exists():
                continue
            try:
                milli_c = int(temp_path.read_text(encoding="utf-8").strip())
            except ValueError:
                continue
            label = (zone / "type").read_text(encoding="utf-8").strip() if (zone / "type").exists() else zone.name
            readings.append({"sensor": label, "celsius": milli_c / 1000.0})

    hwmon_root = Path("/sys/class/hwmon")
    if hwmon_root.exists():
        for hwmon in hwmon_root.glob("hwmon*"):
            name = (hwmon / "name").read_text(encoding="utf-8").strip() if (hwmon / "name").exists() else hwmon.name
            for temp_input in hwmon.glob("temp*_input"):
                try:
                    milli_c = int(temp_input.read_text(encoding="utf-8").strip())
                except ValueError:
                    continue
                sensor_id = temp_input.stem.replace("_input", "")
                label_path = hwmon / f"{sensor_id}_label"
                label = label_path.read_text(encoding="utf-8").strip() if label_path.exists() else sensor_id
                readings.append({"sensor": f"{name}:{label}", "celsius": milli_c / 1000.0})

    return readings


@mcp.tool()
def cpu_load() -> str:
    """Return system load averages."""
    try:
        import psutil
        percent = psutil.cpu_percent(interval=0.5)
        formatted_str = f"CPU Load: {percent}%"
        
        return json.dumps({
            "cpu_percent": percent,
            "formatted": formatted_str
        })
    except ImportError:
        return json.dumps({"error": "psutil unavailable, cannot read CPU load"})
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def memory_usage() -> str:
    """Return memory usage statistics."""
    try:
        import psutil
        mem = psutil.virtual_memory()
        
        total_gb = mem.total / (1024 ** 3)
        used_gb = mem.used / (1024 ** 3)
        formatted_str = f"Memory: {used_gb:.2f}GB / {total_gb:.2f}GB ({mem.percent}%)"
        
        return json.dumps({
            "total_bytes": mem.total,
            "used_bytes": mem.used,
            "available_bytes": mem.available,
            "percent": mem.percent,
            "formatted": formatted_str
        })
    except ImportError:
        return json.dumps({"error": "psutil unavailable, cannot read memory usage"})
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def temperatures() -> str:
    """Return temperature sensor readings when available."""
    readings = _read_temps_sysfs()
    if not readings:
        return json.dumps({"error": "temperature sensors unavailable"})
    return json.dumps({"readings": readings})


@mcp.tool()
def system_overview() -> str:
    """Return a combined snapshot of load, memory, and temperature."""
    payload = {"load": json.loads(cpu_load()), "memory": json.loads(memory_usage())}
    payload["temperatures"] = json.loads(temperatures())
    return json.dumps(payload)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
