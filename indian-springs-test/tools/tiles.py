"""Fetch a Web Mercator tile mosaic for a lat/lon box and save it as PNG plus a JSON of its bounds.

usage: python3 tiles.py <out_prefix> <south> <west> <north> <east> <zoom> [source]
source: usgs (USGS Imagery Only, public domain; default) | s2 (Sentinel-2 cloudless 2016, CC BY 4.0)
"""
import io, json, math, sys, time, urllib.request
from PIL import Image

SOURCES = {
    'usgs': 'https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}',
    's2': 'https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg',
}


def deg2tile(lat, lon, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def tile2deg(x, y, z):
    n = 2 ** z
    lon = x / n * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lat, lon


def main():
    out, s, w, n, e, z = sys.argv[1], *map(float, sys.argv[2:6]), int(sys.argv[6])
    src = sys.argv[7] if len(sys.argv) > 7 else 'usgs'
    x0, y0 = deg2tile(n, w, z)
    x1, y1 = deg2tile(s, e, z)
    tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
    W, H = (tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256
    img = Image.new('RGB', (W, H), (40, 40, 40))
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            url = SOURCES[src].format(z=z, x=tx, y=ty)
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={'User-Agent': 'film-test/0.1'})
                    data = urllib.request.urlopen(req, timeout=30).read()
                    img.paste(Image.open(io.BytesIO(data)).convert('RGB'), ((tx - tx0) * 256, (ty - ty0) * 256))
                    break
                except Exception as ex:  # retry, then leave the tile grey
                    if attempt == 2:
                        print('tile failed', tx, ty, ex)
                    time.sleep(1)
    north, west = tile2deg(tx0, ty0, z)
    south, east = tile2deg(tx1 + 1, ty1 + 1, z)
    img.save(out + '.png')
    meta = {'zoom': z, 'source': src, 'tile_x0': tx0, 'tile_y0': ty0, 'width': W, 'height': H,
            'north': north, 'west': west, 'south': south, 'east': east, 'url': SOURCES[src],
            'fetched': time.strftime('%Y-%m-%d')}
    json.dump(meta, open(out + '.json', 'w'), indent=1)
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
