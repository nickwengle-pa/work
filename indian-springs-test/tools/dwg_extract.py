"""Read the master plan DWG (converted to DXF by LibreDWG's dwg2dxf) and write its geometry in film coordinates.

reads  plan/master_plan.dxf (NAD83 / Pennsylvania South, US survey feet = EPSG:2272), data/grid.json
writes data/dwg.json   local metres (x east, z south, origin at the grid centre):
         boundary [[x,z]...], buildings [{layer, pts}], road_faces / ponds / open_space / villa_lots [[pts]...],
         centerlines / lot_lines / sidewalks / driveways [[pts]...], contours [{z_ft, pts, labelled}], labels [{z_ft, x_m, z_m}]
       data/dwg_check.jpg  linework over the imagery, for a visual check
Contours in the drawing are flat (z = 0); each gets its elevation from the nearest contour label, and unlabelled
2 ft contours are filled in from a surface interpolated through the labelled ones (rounded to the 2 ft interval).
"""
import json, math, os, re
from collections import defaultdict

import numpy as np
from ezdxf import recover, path as dpath
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import polygonize, unary_union, linemerge
from shapely import set_precision
from scipy.interpolate import griddata
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, 'data')

BUILDING = {'wexford units': 'townhouse', 'calvert': 'villa', 'greystone Building': 'greystone', 'Rosecliff': 'rosecliff',
            'BUILDING OUTLINE': 'building', 'TOA CLUBHOUSE': 'clubhouse', 'POOL': 'pool'}
LINES = {'ROAD CENTERLINE': 'centerlines', 'LOT LINE': 'lot_lines', 'SIDEWALK': 'sidewalks', 'town driveways': 'driveways'}


def main():
    grid = json.load(open(os.path.join(DATA, 'grid.json')))
    gx = (grid['bbox3857'][0] + grid['bbox3857'][2]) / 2
    gy = (grid['bbox3857'][1] + grid['bbox3857'][3]) / 2
    k = math.cos(math.radians((grid['lonlat'][1] + grid['lonlat'][3]) / 2))
    tr = Transformer.from_crs('EPSG:2272', 'EPSG:3857', always_xy=True)

    def local(xy):
        X, Y = tr.transform(*np.asarray(xy, float).T)
        return np.c_[(X - gx) * k, -(Y - gy) * k]

    doc, _ = recover.readfile(os.path.join(HERE, 'plan', 'master_plan.dxf'))
    geo = defaultdict(list)      # layer -> list of (kind, ndarray of feet xy)
    labels = []

    def walk(ents, depth=0, parent=None):
        for e in ents:
            t = e.dxftype()
            lay = e.dxf.layer if (e.dxf.layer != '0' or parent is None) else parent
            if t == 'INSERT':
                if depth < 4:
                    try: walk(list(e.virtual_entities()), depth + 1, lay)
                    except Exception: pass
                continue
            if t in ('MTEXT', 'TEXT') and lay == 'PROPOSED CONTOUR LBLS':
                s = e.plain_text() if t == 'MTEXT' else e.dxf.text
                m = re.fullmatch(r'\s*(\d{4})\s*', s or '')
                if m:
                    labels.append((float(m.group(1)), float(e.dxf.insert[0]), float(e.dxf.insert[1])))
                continue
            if t == 'HATCH':
                for bp in e.paths:
                    try:
                        p = dpath.from_hatch_boundary_path(bp)
                        v = np.array([(q.x, q.y) for q in p.flattening(0.5)])
                        if len(v) > 2: geo[lay].append(('poly', v))
                    except Exception: pass
                continue
            if t in ('LINE', 'ARC', 'LWPOLYLINE', 'POLYLINE', 'SPLINE', 'CIRCLE', 'SOLID'):
                try:
                    if t == 'SOLID':
                        v = np.array([e.dxf.vtx0[:2], e.dxf.vtx1[:2], e.dxf.vtx3[:2], e.dxf.vtx2[:2]])
                        geo[lay].append(('poly', v)); continue
                    v = np.array([(q.x, q.y) for q in dpath.make_path(e).flattening(0.5)])
                    if len(v) > 1: geo[lay].append(('line', v))
                except Exception: pass

    walk(doc.modelspace())
    # The property line, open-space fills and aerial clip sit ~33,000 ft east of the rest of the drawing (a reference
    # offset in the export). Find that shift by matching the property line to the PDF-aligned site (data/masks_c.png G).
    import cv2
    from scipy import ndimage as ndi
    W, H = grid['ortho_size']; mpp = grid['ground_m_per_px_ortho']
    s = 4
    site_pdf = ndi.binary_fill_holes(np.asarray(Image.open(os.path.join(DATA, 'masks_c.png')))[..., 1] > 80)[::s, ::s]
    bnd0 = max((v for kind, v in geo['SUBJECT PROPERTY LINE'] if len(v) > 3), key=lambda v: Polygon(v).area)
    def iou(dx, dy):
        q = local(bnd0 + [dx, dy]) / mpp + [W / 2, H / 2]
        m = np.zeros(site_pdf.shape, np.uint8); cv2.fillPoly(m, [np.round(q / s).astype(np.int32)], 1)
        m = m.astype(bool); return (m & site_pdf).sum() / max((m | site_pdf).sum(), 1)
    best = (0, 0, -1)
    for dx in np.arange(-33800, -32800, 20):
        for dy in np.arange(-300, 301, 20):
            v = iou(dx, dy)
            if v > best[2]: best = (dx, dy, v)
    for dx in np.arange(best[0] - 20, best[0] + 21, 4):
        for dy in np.arange(best[1] - 20, best[1] + 21, 4):
            v = iou(dx, dy)
            if v > best[2]: best = (dx, dy, v)
    SHIFT = np.array(best[:2], float)
    print('property-line shift (ft)', SHIFT.round(1).tolist(), 'IoU with the PDF site', round(best[2], 3))
    for L in ('SUBJECT PROPERTY LINE', 'FILL - OPEN SPACE', 'AERIAL CLIP ELEMENT'):
        geo[L] = [(kind, v + SHIFT) for kind, v in geo[L]]
    out = {'shift_ft': SHIFT.tolist(), 'shift_iou': best[2]}
    bnd = [v for kind, v in geo['SUBJECT PROPERTY LINE']]
    bpoly = max((Polygon(v) for v in bnd if len(v) > 3), key=lambda p: p.area)
    out['boundary'] = local(np.array(bpoly.exterior.coords)).round(2).tolist()
    site_ft = bpoly.buffer(200)

    def faces(layers, amin, amax):
        ls = []
        for L in layers:
            for kind, v in geo[L]:
                ls.append(LineString(v) if kind == 'line' else LineString(np.vstack([v, v[:1]])))
        if not ls: return []
        u = unary_union(set_precision(unary_union(ls), 0.05))
        return [p for p in polygonize(u) if amin < p.area < amax and site_ft.contains(p.representative_point())]

    out['buildings'] = []
    for L, cls in BUILDING.items():
        for p in faces([L], 60, 80000):
            out['buildings'].append({'layer': cls, 'pts': local(np.array(p.exterior.coords)).round(2).tolist()})
    out['ponds'] = [local(np.array(p.exterior.coords)).round(2).tolist() for p in faces(['POND OUTLINE'], 2000, 5e6)]
    rf = faces(['ROAD OUTLINE'], 200, 5e6)
    cl = unary_union([LineString(v) for kind, v in geo['ROAD CENTERLINE'] if kind == 'line'])
    out['road_faces'] = [local(np.array(p.exterior.coords)).round(2).tolist() for p in rf
                         if p.intersects(cl) and (p.area / max(p.length, 1)) < 30]   # thin faces that a centreline runs through
    for L, key in LINES.items():
        out[key] = [local(v).round(2).tolist() for kind, v in geo[L] if kind == 'line' and site_ft.intersects(LineString(v))]
    out['open_space'] = [local(v).round(2).tolist() for kind, v in geo['FILL - OPEN SPACE'] if kind == 'poly']
    out['villa_lots'] = [local(v).round(2).tolist() for kind, v in geo['FILL - VILLA LOT'] if kind == 'poly']

    # contours: merge pieces per layer; 10 ft index contours take the labels (nearest within 60 ft), unlabelled index
    # contours are interpolated from labelled ones (rounded to 10 ft); 2 ft contours from the index surface (2 ft)
    def chains_of(layer):
        pieces = [LineString(v) for kind, v in geo[layer] if kind == 'line']
        if not pieces: return []
        merged = linemerge(unary_union(set_precision(unary_union(pieces), 0.1)))
        cs = list(merged.geoms) if hasattr(merged, 'geoms') else [merged]
        return [c for c in cs if c.length > 30 and site_ft.intersects(c)]
    def samples(c, n): return np.array([c.interpolate(f, normalized=True).coords[0] for f in np.linspace(0, 1, n)])
    def infer(P, Z, c, step):
        q = samples(c, 25); g = griddata(P, Z, q, method='linear')
        if np.isnan(g).all(): g = griddata(P, Z, q, method='nearest')
        return float(step * round(np.nanmedian(g) / step))
    major, minor = chains_of('10 CONTOURS PROPOSED'), chains_of('2 CONTOURS PROPOSED')
    zmaj = [None] * len(major)
    for z, x, y in labels:
        d = [c.distance(Point(x, y)) for c in major]
        if d and min(d) < 60: zmaj[int(np.argmin(d))] = z
    lab = [i for i, z in enumerate(zmaj) if z is not None]
    P = np.vstack([samples(major[i], 40) for i in lab]); Z = np.repeat([zmaj[i] for i in lab], 40)
    for i, c in enumerate(major):
        if zmaj[i] is None: zmaj[i] = infer(P, Z, c, 10)
    P = np.vstack([samples(c, 40) for c in major]); Z = np.repeat(zmaj, 40)
    zmin_ = [infer(P, Z, c, 2) for c in minor]
    chains = major + minor
    zs = zmaj + zmin_
    out['contours'] = [{'z_ft': zs[i], 'major': i < len(major), 'labelled': i in lab,
                        'pts': local(np.array(c.coords)).round(2).tolist()} for i, c in enumerate(chains)]
    lp = local(np.array([[x, y] for z, x, y in labels])) if labels else []
    out['labels'] = [{'z_ft': z, 'x_m': float(p[0]), 'z_m': float(p[1])} for (z, x, y), p in zip(labels, lp)]
    json.dump(out, open(os.path.join(DATA, 'dwg.json'), 'w'))
    print({k: (len(v) if isinstance(v, list) else v) for k, v in out.items()}, 'index contours', len(major), 'labelled', len(lab), 'minor', len(minor))

    # check image
    im = Image.open(os.path.join(DATA, 'ortho.jpg')).convert('RGB').point(lambda v: int(v * .55))
    d = ImageDraw.Draw(im)
    px = lambda pts: [(x / mpp + W / 2, z / mpp + H / 2) for x, z in pts]
    for p in out['road_faces']: d.polygon(px(p), fill=(70, 70, 70))
    for p in out['ponds']: d.polygon(px(p), fill=(60, 140, 170))
    for c in out['contours']:
        v = int(np.clip((c['z_ft'] - 1150) / 190, 0, 1) * 255)
        d.line(px(c['pts']), fill=(255, v, 60), width=1)
    for b in out['buildings']: d.polygon(px(b['pts']), fill=(240, 235, 225))
    d.line(px(out['boundary']), fill=(255, 60, 60), width=3)
    im.crop((300, 250, 1900, 1750)).resize((1000, 938)).save(os.path.join(DATA, 'dwg_check.jpg'), quality=85)


if __name__ == '__main__':
    main()
