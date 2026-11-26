"""Download the site's real-world layers on one shared Web Mercator grid.

  imagery : USGS Imagery Only (The National Map), public domain   -> data/ortho.jpg
  terrain : USGS 3DEP bare-earth elevation (1 m where available)   -> data/dem.npy (float32 metres, NAVD88)
  grid    : data/grid.json (bounds in EPSG:3857 and lon/lat, sizes, ground metres per pixel, download log)

Run with the library venv:  "$LIB/.venv/bin/python" tools/fetch_site.py
"""
import io, json, math, os, time, urllib.parse, urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, 'data')
os.makedirs(DATA, exist_ok=True)

# site box with margin (lon/lat); Indian Springs Estates, White Township, Indiana County, PA
WEST, SOUTH, EAST, NORTH = -79.1790, 40.5830, -79.1570, 40.5990
IMG_W = 2400            # imagery width in pixels (~0.8 m on the ground)
DEM_W = 1200            # elevation grid width (~1.6 m)

R = 6378137.0


def merc(lon, lat):
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def get(url, params, tries=4):
    full = url + '?' + urllib.parse.urlencode(params)
    for k in range(tries):
        try:
            req = urllib.request.Request(full, headers={'User-Agent': 'site-film-test/0.1'})
            return urllib.request.urlopen(req, timeout=180).read(), full
        except Exception as ex:
            if k == tries - 1:
                raise
            print('retry', ex)
            time.sleep(3)


def main():
    x0, y0 = merc(WEST, SOUTH)
    x1, y1 = merc(EAST, NORTH)
    aspect = (y1 - y0) / (x1 - x0)
    img_h, dem_h = round(IMG_W * aspect), round(DEM_W * aspect)
    bbox = f'{x0},{y0},{x1},{y1}'
    scale = math.cos(math.radians((SOUTH + NORTH) / 2))   # mercator metres -> ground metres
    log = []

    data, url = get('https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/export',
                    {'bbox': bbox, 'bboxSR': 3857, 'imageSR': 3857, 'size': f'{IMG_W},{img_h}',
                     'format': 'jpg', 'f': 'image'})
    Image.open(io.BytesIO(data)).convert('RGB').save(os.path.join(DATA, 'ortho.jpg'), quality=92)
    log.append({'layer': 'imagery', 'url': url, 'date': time.strftime('%Y-%m-%d'),
                'licence': 'USGS The National Map, public domain'})

    data, url = get('https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage',
                    {'bbox': bbox, 'bboxSR': 3857, 'imageSR': 3857, 'size': f'{DEM_W},{dem_h}',
                     'format': 'tiff', 'pixelType': 'F32', 'interpolation': 'RSP_BilinearInterpolation',
                     'f': 'image'})
    dem = np.array(Image.open(io.BytesIO(data)), dtype=np.float32)
    np.save(os.path.join(DATA, 'dem.npy'), dem)
    log.append({'layer': 'elevation', 'url': url, 'date': time.strftime('%Y-%m-%d'),
                'licence': 'USGS 3DEP, public domain'})

    grid = {'bbox3857': [x0, y0, x1, y1], 'lonlat': [WEST, SOUTH, EAST, NORTH],
            'ortho_size': [IMG_W, img_h], 'dem_size': [DEM_W, dem_h],
            'ground_m_per_px_ortho': (x1 - x0) * scale / IMG_W,
            'ground_m_per_px_dem': (x1 - x0) * scale / DEM_W,
            'width_m': (x1 - x0) * scale, 'height_m': (y1 - y0) * scale,
            'dem_min': float(np.nanmin(dem)), 'dem_max': float(np.nanmax(dem)), 'downloads': log}
    json.dump(grid, open(os.path.join(DATA, 'grid.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in grid.items() if k != 'downloads'}, indent=1))


if __name__ == '__main__':
    main()
