# -*- coding: utf-8 -*-
"""
开发者: NBT
开发时间: 2026-12-02
文件名: city_terrain.py
功能说明: 对齐 Copernicus 高程瓦片并生成城市地形与道路坡度
版本号：2.0
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from csv import DictReader, DictWriter
from hashlib import file_digest
from itertools import product
import json
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

from config import CITY_TERRAIN_RESOLUTION_M, CITY_TRAINING_DIR
from .city_training_data import render_map
from .scenario import load_scenario
from .visualization import _terrain_file


DEM_NAME = "Copernicus DEM GLO-30 Public"
DEM_BUCKET = "https://copernicus-dem-30m.s3.amazonaws.com"
DEM_REFERENCE = "https://registry.opendata.aws/copernicus-dem/"
DEM_LICENSE = "https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM"
DEM_ATTRIBUTION = ("Copernicus DEM © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 "
                   "provided under COPERNICUS by the European Union and ESA; all rights reserved.")
ROAD_SMOOTHING_M = 50.0
INDEX_NAME = "index.csv"
TILE_INDEX_NAME = "dem_tiles.csv"


def tile_names(bounds):
    """根据经纬度范围返回覆盖该区域的 GLO-30 瓦片名。"""
    west, south, east, north = bounds
    for lat, lon in product(range(floor(south), ceil(north)), range(floor(west), ceil(east))):
        ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
        yield f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def grid_spec(scene):
    """为地图和采样缓冲区计算同源的 UTM 网格与源坐标边界。"""
    step = CITY_TERRAIN_RESOLUTION_M
    margin = ceil(4 * ROAD_SMOOTHING_M / step) + 1
    origin_x, origin_y = scene["source"]["local_origin_utm_m"]
    west, south, east, north = (v * 1000 for v in scene["map_bounds"])
    crs = f'EPSG:{scene["source"]["projection_epsg"]}'
    x = west + np.arange(ceil((east - west) / step - 1e-8) + 1) * step
    y = south + np.arange(ceil((north - south) / step - 1e-8) + 1) * step
    reach = (margin + .5) * step
    bounds = (origin_x + x[0] - reach, origin_y + y[0] - reach,
              origin_x + x[-1] + reach, origin_y + y[-1] + reach)
    geographic = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    # 给双线性重采样留出源像素，同时覆盖投影后的角点像素。
    expanded = tuple(value + offset for value, offset in zip(geographic, (-.0015, -.0015, .0015, .0015)))
    return x, y, margin, bounds, expanded, crs


def read_grid(scene, datasets):
    """将高程投影到地图的 UTM 网格并保留道路采样所需的缓冲。"""
    x, y, margin, bounds, geographic, crs = grid_spec(scene)
    sources = [datasets[name] for name in tile_names(geographic)]
    raw, transform = merge(sources, bounds=geographic, nodata=np.nan, dtype="float32")
    values = np.full((len(y) + 2 * margin, len(x) + 2 * margin), np.nan, dtype=np.float32)
    reproject(raw[0], values, src_transform=transform, src_crs=sources[0].crs, src_nodata=np.nan,
              dst_transform=from_origin(bounds[0], bounds[3], CITY_TERRAIN_RESOLUTION_M, CITY_TERRAIN_RESOLUTION_M),
              dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=2)
    if not np.isfinite(values).all():
        raise ValueError(f'{scene["source"]["scenario_id"]} 高程网格存在未覆盖像元')
    return x / 1000, y / 1000, values[::-1], margin


def add_elevation(scene, grid, tiles, terrain_path):
    """写出网格并由平滑地表采样更新道路高程与坡度。"""
    x, y, padded, margin = grid
    step = CITY_TERRAIN_RESOLUTION_M
    height = padded[margin:-margin, margin:-margin]
    road_surface = gaussian_filter(padded, sigma=ROAD_SMOOTHING_M / step)
    for road in scene["road_edges"]:
        xy = np.asarray(road["geometry_km"], dtype=np.float64)
        grid_xy = (xy - (x[0], y[0])) * (1000 / step) + margin
        elevations = map_coordinates(road_surface, grid_xy.T[::-1], order=1, prefilter=False).astype(np.float64).round(5)
        metres = np.linalg.norm(np.diff(xy, axis=0), axis=1) * 1000
        slopes = np.divide(100 * np.diff(elevations), metres, out=np.zeros_like(metres), where=metres > 0)
        road.update(elevation_m=elevations.tolist(), local_slope_percent=slopes.tolist(),
                    min_slope_percent=float(slopes.min()), max_slope_percent=float(slopes.max()),
                    slope_percent=float(100 * (elevations[-1] - elevations[0]) / (road["length_km"] * 1000)))
    np.savez_compressed(terrain_path, x_km=x, y_km=y, elevation_m=height)
    scene.update(terrain_file=terrain_path.name, terrain_resolution_m=step,
                 elevation_range_m=[float(height.min()), float(height.max())])
    scene["source"]["elevation_model"] = "Copernicus GLO-30 地表高程重采样，沿道路估算坡度"
    scene["source"]["elevation"] = {
        "dataset": DEM_NAME, "release": "2021 AWS distribution", "reference_url": DEM_REFERENCE,
        "license_url": DEM_LICENSE, "attribution": DEM_ATTRIBUTION, "vertical_datum": "EGM2008",
        "native_resolution": "1 arc-second nominal (approximately 30 m)",
        "grid_spacing_m": step, "grid_resampling": "bilinear",
        "road_smoothing_gaussian_sigma_m": ROAD_SMOOTHING_M, "tiles": tiles,
        "road_elevation_note": "地表高程包含植被与建筑，无法按桥梁、隧道或立交分别还原道路标高。",
    }


def validate(path, scene):
    """核对场景、栅格和道路剖面，并通过仿真与绘图路径读回。"""
    scenario = load_scenario(path, 500.0)
    terrain = _terrain_file(scenario)
    if terrain != path.parent / scene["terrain_file"]:
        raise ValueError(f"{path.stem} 地形路径未能解析")
    with np.load(terrain) as archive:
        x, y, height = (archive[field] for field in ("x_km", "y_km", "elevation_m"))
    step = CITY_TERRAIN_RESOLUTION_M / 1000
    xmin, ymin, xmax, ymax = scenario.map_bounds
    if (height.shape != (len(y), len(x)) or not np.isfinite(height).all()
            or not np.allclose(np.diff(x), step) or not np.allclose(np.diff(y), step)
            or not np.allclose([x[0], y[0]], [xmin, ymin])
            or not 0 <= x[-1] - xmax + 1e-9 <= step + 1e-8
            or not 0 <= y[-1] - ymax + 1e-9 <= step + 1e-8
            or not np.allclose([height.min(), height.max()], scenario.elevation_range_m)):
        raise ValueError(f"{path.stem} 的高程网格边界、分辨率或高程范围不一致")
    node_heights = {}
    for edge in scenario.edges:
        heights = np.asarray(edge.elevation_m)
        slopes = np.asarray(edge.local_slope_percent)
        lengths = np.linalg.norm(np.diff(np.asarray(edge.geometry_km), axis=0), axis=1) * 1000
        if (len(heights) != len(edge.geometry_km) or len(slopes) != len(heights) - 1
                or not np.isfinite(heights).all() or not np.isfinite(slopes).all()
                or not np.allclose(slopes * lengths, 100 * np.diff(heights))
                or not np.isclose(edge.slope_percent * edge.length_km * 1000, 100 * (heights[-1] - heights[0]))):
            raise ValueError(f"{path.stem} 的道路 {edge.key} 高程与坡度不一致")
        for node, value in ((edge.start, heights[0]), (edge.end, heights[-1])):
            if not np.isclose(node_heights.setdefault(node, value), value, atol=.001, rtol=0):
                raise ValueError(f"{path.stem} 的道路节点 {node} 高程不一致")


def build_dataset(source_dir, tile_dir, output, limit=None):
    """在空目标目录生成并逐张验收带高程的城市数据集。"""
    with (source_dir / INDEX_NAME).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(DictReader(stream))[:limit]
    sources = [source_dir / row["scenario_json"] for row in rows]
    required = [list(tile_names(grid_spec(json.loads(path.read_text(encoding="utf-8")))[4])) for path in sources]
    names = sorted({name for coverage in required for name in coverage})
    tiles = {}
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(output)
    with ExitStack() as stack, TemporaryDirectory(prefix=".elevation-", dir=output) as temp:
        work = Path(temp)
        datasets = {}
        for name in names:
            path = tile_dir / f"{name}.tif"
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            raster = stack.enter_context(rasterio.open(path))
            if raster.crs is None or raster.crs.to_epsg() != 4326:
                raise ValueError(f"瓦片坐标系无效 {name}")
            datasets[name] = raster
            tiles[name] = {"tile": name, "url": f"{DEM_BUCKET}/{name}/{name}.tif", "sha256": digest}
        for index, (row, source, coverage) in enumerate(zip(rows, sources, required), 1):
            scene = json.loads(source.read_text(encoding="utf-8"))
            path = work / row["scenario_json"]
            path.parent.mkdir()
            terrain = path.with_name(f"{path.stem}_terrain_25m.npz")
            used = [tiles[name] for name in coverage]
            grid = read_grid(scene, datasets)
            add_elevation(scene, grid, used, terrain)
            path.write_text(json.dumps(scene, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            validate(path, scene)
            x, y, height, margin = grid
            render_map(scene, work / row["overview_png"], (x, y, height[margin:-margin, margin:-margin]))
            road_slopes = [road["slope_percent"] for road in scene["road_edges"]]
            row.update(terrain_npz=terrain.relative_to(work).as_posix(), terrain_source=DEM_NAME,
                       elevation_min_m=round(scene["elevation_range_m"][0], 3),
                       elevation_max_m=round(scene["elevation_range_m"][1], 3),
                       road_slope_min_percent=round(min(road_slopes), 5), road_slope_max_percent=round(max(road_slopes), 5))
            if index == 1 or index % 20 == 0:
                print(f"{index}/{len(rows)} {path.stem}: {row['elevation_min_m']} to {row['elevation_max_m']} m", flush=True)
        for filename, records in ((INDEX_NAME, rows), (TILE_INDEX_NAME, list(tiles.values()))):
            with (work / filename).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        for path in work.iterdir():
            path.rename(output / path.name)


def main():
    """提供已有城市场景的离线高程批处理入口。"""
    parser = argparse.ArgumentParser(description="为城市训练 JSON 接入 Copernicus GLO-30 高程")
    parser.add_argument("tile_dir", type=Path, help="存放原始 GLO-30 GeoTIFF 的目录")
    parser.add_argument("--source", type=Path, default=CITY_TRAINING_DIR)
    parser.add_argument("--output", type=Path, required=True, help="存放更新数据的空目录")
    parser.add_argument("--limit", type=int, help="仅处理索引中的前 N 张图")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")
    build_dataset(args.source, args.tile_dir, args.output, args.limit)


if __name__ == "__main__":
    main()
