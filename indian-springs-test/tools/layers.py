"""Turn the georeferenced master plan into film layers on the site grid.

reads  plan/hi-1.png (sheet at 150 dpi), data/grid.json, data/dem.npy, data/plan_georef.json
writes data/masks_a.png  RGB @ ortho grid: R soil (disturbed area), G road, B road draw order (0..1)
       data/masks_b.png  RGB: R stormwater basin, G lake, B silt-fence line (limit of disturbance)
       data/masks_c.png  RGB: R lawn, G site line
       data/terrain.bin  float32 [existing heights][proposed heights], row-major nz x nx, metres (not exaggerated)
       data/terrain.json {nx, nz, width_m, height_m, emin, emax, centroid}
       data/buildings.json [{cls, pts:[[x,z]...], base_m, h_m, cx, cz}]   local metres, x east, z south, origin grid centre
       data/labels.json  [{id, text, x_m, z_m}]
The proposed surface is SCHEMATIC: pads levelled at the median existing grade, roads and lots smoothed, basins dug.
It is not the design grading on the sheet.
"""
import json, os
from collections import deque

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, 'data')

PALETTE = {  # flat fills on the sheet (RGB)
    'lake': (128, 255, 255), 'scm': (120, 188, 200), 'il': (76, 160, 242), 'red': (254, 0, 0),
    'sf_lot': (212, 245, 255), 'patio_lot': (204, 185, 242), 'open': (222, 255, 102),
    'townhouse': (204, 126, 31), 'patio_th': (230, 194, 153), 'road': (120, 120, 120), 'white': (255, 255, 255),
}
MESH_NX = 480


def color_mask(a, rgb, tol=26):
    d = np.abs(a.astype(np.int16) - np.array(rgb, np.int16)).sum(-1)
    return d < tol


def main():
    grid = json.load(open(os.path.join(DATA, 'grid.json')))
    geo = json.load(open(os.path.join(DATA, 'plan_georef.json')))
    W, H = grid['ortho_size']
    mpp = grid['ground_m_per_px_ortho']
    M = np.array(geo['matrix'], np.float64)
    fx0, fy0, fx1, fy1 = geo['frame']

    sheet = np.asarray(Image.open(os.path.join(HERE, 'plan', 'hi-1.png')).convert('RGB'))
    a = np.zeros_like(sheet)
    a[fy0:fy1, fx0:fx1] = sheet[fy0:fy1, fx0:fx1]            # map frame only
    a[3120:3570, 4560:5070] = 0                               # legend box
    m = {k: color_mask(a, v) for k, v in PALETTE.items()}
    m['red'] |= color_mask(a, (255, 0, 0))

    k3 = np.ones((3, 3), np.uint8)
    # site = union of the plan's distinctive fills (never found in the aerial backdrop; grey and white are),
    # closed across roads and graded areas, largest piece, holes filled
    # site = inside the heavy red dashed property line (~16 px thick; neighbouring parcel lines are thin):
    # keep thick red, join the dashes, fill the inside, take the largest piece
    thick = cv2.morphologyEx(m['red'].astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    joined = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101)))
    filled = ndi.binary_fill_holes(joined).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(filled)
    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    site = cv2.morphologyEx((lab == big).astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0

    def clean(mk, close=5, opn=0):
        x = mk.astype(np.uint8)
        if close:
            x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
        if opn:
            x = cv2.morphologyEx(x, cv2.MORPH_OPEN, np.ones((opn, opn), np.uint8))
        return (x > 0) & site

    lake = clean(m['lake'], 9)
    lake = ndi.binary_fill_holes(lake)
    scm = ndi.binary_fill_holes(clean(m['scm'], 7, 3))
    openm = clean(m['open'], 9)
    road = clean(m['road'], 5, 3)
    # red buildings are split by black roof lines; the dashed boundary is ~16 px thick: bridge, then keep thick shapes
    red = cv2.morphologyEx(m['red'].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(red)
    keep = []
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        if stats[i, cv2.CC_STAT_AREA] > 1500 and cv2.distanceTransform(comp, cv2.DIST_L2, 3).max() > 11:
            keep.append(i)
    red = ndi.binary_fill_holes(np.isin(lab, keep)) & site
    bld = {'townhouse': clean(m['townhouse'], 0, 3), 'patio_th': clean(m['patio_th'], 0, 3),
           'il': clean(m['il'], 5, 5), 'commercial': red}
    lots = clean(m['sf_lot'] | m['patio_lot'], 5)
    disturbed = site & ~openm & ~lake

    # warp plan-res masks to the ortho grid and the DEM grid
    def warp(mk, size, Mx, interp=cv2.INTER_AREA):
        return cv2.warpAffine(mk.astype(np.float32), Mx, size, flags=cv2.INTER_LINEAR)

    Mo = M
    Md = M * 0.5
    dw, dh = grid['dem_size']
    o = {k: warp(v, (W, H), Mo) for k, v in
         dict(site=site, lake=lake, scm=scm, road=road, lots=lots, dist=disturbed,
              bld=np.any(np.stack(list(bld.values())), 0)).items()}
    d = {k: warp(v, (dw, dh), Md) > 0.5 for k, v in
         dict(site=site, lake=lake, scm=scm, road=road, dist=disturbed).items()}

    # ---- terrain: existing and schematic proposed (DEM grid) ----
    E = np.load(os.path.join(DATA, 'dem.npy')).astype(np.float32)
    bad = ~np.isfinite(E) | (E < -1000)
    if bad.any():
        E[bad] = np.nanmedian(E[~bad])
    dmp = grid['ground_m_per_px_dem']
    wD = ndi.gaussian_filter(d['dist'].astype(np.float32), 3)
    Gs = ndi.gaussian_filter(E, 40 / dmp)
    P = E * (1 - wD) + Gs * wD

    # balance earthwork (schematic): shift the smoothed surface so cut ~ fill outside the basins
    bal = d['dist'] & ~d['scm']
    off = float(np.mean((E - P)[bal]))
    P = P + wD * off
    Gs = Gs + off
    # building pads: median graded level under each footprint, feathered
    buildings = []
    padH = np.zeros_like(E); padW = np.zeros_like(E)
    for cls, mk in bld.items():
        cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 120:                        # < 120 ft^2: text, specks
                continue
            if cls in ('townhouse', 'patio_th'):
                poly = cv2.boxPoints(cv2.minAreaRect(c))
            else:
                poly = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(np.float32)
            op = (np.c_[poly, np.ones(len(poly))] @ Mo.T)    # -> ortho px
            dp = op * 0.5
            fp = np.zeros((dh, dw), np.uint8)
            cv2.fillPoly(fp, [np.round(dp).astype(np.int32)], 1)
            fp = fp.astype(bool)
            if fp.sum() < 2:
                continue
            base = float(np.median(Gs[fp]))
            grow = ndi.binary_dilation(fp, iterations=3)
            padH[grow] = base; padW[grow] = 1
            area = cv2.contourArea(c) * 0.3048 ** 2
            h = {'townhouse': 8.5, 'patio_th': 6.0, 'il': 14.0}.get(cls, 11.0 if area > 700 else 6.5)
            pts = [[float((x - W / 2) * mpp), float((y - H / 2) * mpp)] for x, y in op]
            cx, cz = np.mean(pts, 0)
            buildings.append({'cls': cls, 'pts': pts, 'base_m': base, 'h_m': h, 'cx': float(cx), 'cz': float(cz),
                              'area_m2': float(area)})
    # feather weights and heights together (a weighted mean), so pad edges blend into the graded surface
    padWs = ndi.gaussian_filter(padW, 2)
    padHe = ndi.gaussian_filter(padH * padW, 2) / np.maximum(padWs, 1e-6)
    P = np.where(padWs > 1e-4, P * (1 - padWs) + padHe * padWs, P)
    # roads: follow a smoother grade
    wR = ndi.gaussian_filter(d['road'].astype(np.float32), 2)
    P = P * (1 - wR) + ndi.gaussian_filter(P, 6) * wR
    # stormwater basins: dug bowls up to 3 m deep
    depth = np.minimum(ndi.distance_transform_edt(d['scm']) * dmp / 6.0, 1.0) * 3.0
    P = P - ndi.gaussian_filter(depth, 1.5)
    P = np.where(d['lake'], E, P)

    # resample to the mesh grid
    nx = MESH_NX
    nz = round(MESH_NX * dh / dw)
    zoom = (nz / dh, nx / dw)
    Em = ndi.zoom(E, zoom, order=1).astype(np.float32)
    Pm = ndi.zoom(P, zoom, order=1).astype(np.float32)
    with open(os.path.join(DATA, 'terrain.bin'), 'wb') as f:
        f.write(Em.tobytes()); f.write(Pm.tobytes())

    # ---- road draw order: distance along the road network from site entrances (DEM grid) ----
    edge = d['site'] & ~ndi.binary_erosion(d['site'], iterations=2)
    seeds = d['road'] & ndi.binary_dilation(edge, iterations=6)
    dist = np.full(d['road'].shape, np.inf, np.float32)
    q = deque()
    for y, x in zip(*np.nonzero(seeds)):
        dist[y, x] = 0; q.append((y, x))
    R_ = d['road']
    while q:
        y, x = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < dh and 0 <= xx < dw and R_[yy, xx] and dist[yy, xx] == np.inf:
                    dist[yy, xx] = dist[y, x] + 1; q.append((yy, xx))
    fin = np.isfinite(dist)
    order = np.ones_like(dist)
    if fin.any():
        order[fin] = dist[fin] / dist[fin].max()
    order_o = cv2.resize(ndi.grey_dilation(order * fin + (~fin) * 1.0, size=3), (W, H), interpolation=cv2.INTER_NEAREST)

    # ---- textures (ortho grid) ----
    soil = cv2.GaussianBlur(o['dist'], (0, 0), 2.0)
    lawn = np.clip(o['dist'] - o['road'] - o['scm'] - o['bld'], 0, 1)
    lod = o['dist'] > 0.5
    silt = cv2.GaussianBlur((lod & ~ndi.binary_erosion(lod, iterations=3)).astype(np.float32), (0, 0), 0.8)
    st = o['site'] > 0.5
    sline = cv2.GaussianBlur((st & ~ndi.binary_erosion(st, iterations=4)).astype(np.float32), (0, 0), 0.8)
    u8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    # RGB only: browsers may drop colour where alpha is 0
    Image.fromarray(np.dstack([u8(soil), u8(o['road']), u8(order_o)]), 'RGB').save(os.path.join(DATA, 'masks_a.png'))
    Image.fromarray(np.dstack([u8(o['scm']), u8(o['lake']), u8(silt * 1.5)]), 'RGB').save(
        os.path.join(DATA, 'masks_b.png'))
    Image.fromarray(np.dstack([u8(lawn), u8(sline * 1.5), np.zeros_like(u8(lawn))]), 'RGB').save(
        os.path.join(DATA, 'masks_c.png'))

    ys, xs = np.nonzero(st)
    centroid = [float((xs.mean() - W / 2) * mpp), float((ys.mean() - H / 2) * mpp)]
    json.dump({'nx': nx, 'nz': nz, 'width_m': grid['width_m'], 'height_m': grid['height_m'],
               'emin': float(Em.min()), 'emax': float(Em.max()), 'centroid': centroid,
               'cut_m3': float(np.clip(E - P, 0, None).sum() * dmp * dmp),
               'fill_m3': float(np.clip(P - E, 0, None).sum() * dmp * dmp)},
              open(os.path.join(DATA, 'terrain.json'), 'w'), indent=1)
    json.dump(buildings, open(os.path.join(DATA, 'buildings.json'), 'w'))

    # labels at the centre of each feature (ortho px -> local metres)
    def centre(mk):
        yy, xx = np.nonzero(mk)
        return float((xx.mean() - W / 2) * mpp), float((yy.mean() - H / 2) * mpp)
    labels = [{'id': 'lake', 'text': 'Lake', **dict(zip(('x_m', 'z_m'), centre(o['lake'] > 0.5)))}]
    for cls, text in (('townhouse', '230 townhouses'), ('il', 'Independent living · 200 units'),
                      ('patio_th', '32 patio townhomes')):
        bs = [b for b in buildings if b['cls'] == cls]
        if bs:
            labels.append({'id': cls, 'text': text, 'x_m': float(np.mean([b['cx'] for b in bs])),
                           'z_m': float(np.mean([b['cz'] for b in bs]))})
    json.dump(labels, open(os.path.join(DATA, 'labels.json'), 'w'), indent=1)
    counts = {}
    for b in buildings:
        counts[b['cls']] = counts.get(b['cls'], 0) + 1
    print('buildings', counts, 'mesh', nx, nz, 'terrain', json.load(open(os.path.join(DATA, 'terrain.json'))))


if __name__ == '__main__':
    main()
