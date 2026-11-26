"""Film layers from the DWG: the design's proposed ground, building footprints, contour and centreline glow, trees.

reads  data/dwg.json, data/dem.npy, data/grid.json, data/masks_a.png (paving / disturbed area from the PDF),
       data/buildings_pdf.json (PDF tracing: only for buildings the DWG has no outline for), data/ortho.jpg (canopy)
writes data/terrain.bin  [existing][graded, basins not dug][basin dig depth][basin order] float32, mesh grid;\n       data/terrain.json, data/basins.json [{pts, rim_m, bottom_m, pool_m, order}]
       data/buildings.json  [{cls, pts, base_m, h_m, cx, cz}]  (DWG footprints + PDF fill-ins)
       data/masks_c.png  G = property line from the DWG (R lawn kept)
       data/masks_d.png  R contour lines (index 1.0, 2 ft 0.5), G contour elevation (0..1), B road centrelines
       data/masks_e.png  R centreline draw order (0..1 from the entrances; 1 = never)
       data/trees.json   {old: [[x, z, h, cleared]], new: [[x, z, h]]}
       data/stripes.json [[[x, z, order]...] per centreline];  data/lake.json [{pts, level_m}]
The proposed surface interpolates the design contours (elevations from the sheet's labels) and blends into the
existing USGS ground where there are no contours.
"""
import json, os

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import griddata

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, 'data')
FT = 0.3048006096
MESH_NX = 480
HEIGHT = {'townhouse': 9.5, 'villa': 7.0, 'greystone': 12.0, 'rosecliff': 8.0, 'building': 11.0, 'clubhouse': 8.0,
          'il': 14.0, 'commercial': 11.0, 'patio_th': 6.0}
rng = np.random.default_rng(11)


def area_centroid(v):
    v = np.asarray(v, float); x, y = v[:, 0], v[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y; a = cr.sum() / 2
    return [float(((x + x1) * cr).sum() / (6 * a)), float(((y + y1) * cr).sum() / (6 * a))]


def main():
    grid = json.load(open(os.path.join(DATA, 'grid.json')))
    dwg = json.load(open(os.path.join(DATA, 'dwg.json')))
    W, H = grid['ortho_size']; mpo = grid['ground_m_per_px_ortho']
    dw, dh = grid['dem_size']; mpd = grid['ground_m_per_px_dem']
    E = np.load(os.path.join(DATA, 'dem.npy')).astype(np.float32)
    to_d = lambda pts: np.asarray(pts) / mpd + [dw / 2, dh / 2]
    to_o = lambda pts: np.asarray(pts) / mpo + [W / 2, H / 2]

    site_d = np.zeros((dh, dw), np.uint8); cv2.fillPoly(site_d, [np.round(to_d(dwg['boundary'])).astype(np.int32)], 1)
    site_d = site_d.astype(bool)

    # ---- proposed ground from the contours ----
    pts, zz = [], []
    for c in dwg['contours']:
        v = np.asarray(c['pts'])
        seglen = np.r_[0, np.cumsum(np.hypot(*np.diff(v, axis=0).T))]
        s = np.arange(0, seglen[-1], 2.0)
        pts.append(np.c_[np.interp(s, seglen, v[:, 0]), np.interp(s, seglen, v[:, 1])]); zz.append(np.full(len(s), c['z_ft'] * FT))
    pts = to_d(np.vstack(pts)); zz = np.concatenate(zz)
    yy, xx = np.mgrid[0:dh, 0:dw]
    Pint = griddata(pts, zz, (xx, yy), method='linear').astype(np.float32)
    near = np.zeros((dh, dw), bool); ip = np.round(pts).astype(int)
    ok = (ip[:, 0] >= 0) & (ip[:, 0] < dw) & (ip[:, 1] >= 0) & (ip[:, 1] < dh)
    near[ip[ok, 1], ip[ok, 0]] = True
    dist = ndi.distance_transform_edt(~near) * mpd
    w = np.clip(1 - (dist - 6) / 24, 0, 1) * site_d * np.isfinite(Pint)
    w = ndi.gaussian_filter(w.astype(np.float32), 2)
    Pint = np.where(np.isfinite(Pint), Pint, E)
    P = E + w * (ndi.gaussian_filter(Pint, 1.2) - E)
    diff = (Pint - E)[(w > 0.95)]
    print('design contours vs USGS ground: median %.2f m, p5 %.2f, p95 %.2f' % (np.median(diff), *np.percentile(diff, [5, 95])))

    # ---- parking lots: a plane per lot (paving mask minus the streets), slope capped at 5 % ----
    pave_o = np.asarray(Image.open(os.path.join(DATA, 'masks_a.png')))[..., 1] > 128
    pave = cv2.resize(pave_o.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST).astype(bool)
    lots = cv2.morphologyEx(pave.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n_l, lab_l = cv2.connectedComponents(lots)
    lw = np.zeros_like(P); lh = np.zeros_like(P); nlev = 0
    for i in range(1, n_l):
        m = ndi.binary_dilation(lab_l == i, iterations=2)
        if m.sum() * mpd ** 2 < 400: continue
        ys_, xs_ = np.nonzero(m); A_ = np.c_[xs_ * mpd, ys_ * mpd, np.ones(len(xs_))]
        (a, b, c), *_ = np.linalg.lstsq(A_, P[m], rcond=None)
        slope = np.hypot(a, b); mx_, my_ = xs_.mean() * mpd, ys_.mean() * mpd; zc = a * mx_ + b * my_ + c
        if slope > 0.05: a, b = a * 0.05 / slope, b * 0.05 / slope
        lh[m] = zc + a * (xs_ * mpd - mx_) + b * (ys_ * mpd - my_); lw[m] = 1; nlev += 1
    lws = ndi.gaussian_filter(lw, 1.5); lhs = ndi.gaussian_filter(lh * lw, 1.5) / np.maximum(lws, 1e-6)
    P = np.where(lws > 1e-4, P * (1 - lws) + lhs * lws, P)
    print('parking lots levelled', nlev)

    # ---- buildings: DWG footprints, PDF fill-ins (independent living, commercial with no DWG outline nearby) ----
    pdf_b = json.load(open(os.path.join(DATA, 'buildings_pdf.json')))
    out = []
    def add(cls, pts):
        v = np.asarray(pts, float)
        if len(v) < 3: return
        m = np.zeros((dh, dw), np.uint8); cv2.fillPoly(m, [np.round(to_d(v)).astype(np.int32)], 1); m = m.astype(bool)
        base = float(np.median(P[m])) if m.any() else float(P[int(np.clip(to_d(v.mean(0))[1], 0, dh - 1)), int(np.clip(to_d(v.mean(0))[0], 0, dw - 1))])
        out.append({'cls': cls, 'pts': v.round(2).tolist(), 'base_m': base, 'h_m': HEIGHT.get(cls, 8.0),
                    'cx': float(v[:, 0].mean()), 'cz': float(v[:, 1].mean())})
    for b in dwg['buildings']:
        if b['layer'] != 'pool': add(b['layer'], b['pts'])
    for b in pdf_b:
        if b['cls'] in ('il', 'commercial') and not any(np.hypot(o['cx'] - b['cx'], o['cz'] - b['cz']) < 18 for o in out):
            add(b['cls'], b['pts'])
    json.dump(out, open(os.path.join(DATA, 'buildings.json'), 'w'))
    # flatten pads under footprints (weighted mean so the edges blend)
    padH = np.zeros_like(P); padW = np.zeros_like(P)
    for b in out:
        m = np.zeros((dh, dw), np.uint8); cv2.fillPoly(m, [np.round(to_d(b['pts'])).astype(np.int32)], 1)
        m = ndi.binary_dilation(m.astype(bool), iterations=2); padH[m] = b['base_m']; padW[m] = 1
    pw = ndi.gaussian_filter(padW, 1.5); ph = ndi.gaussian_filter(padH * padW, 1.5) / np.maximum(pw, 1e-6)
    P = np.where(pw > 1e-4, P * (1 - pw) + ph * pw, P)

    # ---- stormwater basins (PDF basin fills): the surface before digging + a dig depth, dug one by one in phase 04 ----
    scm_o = np.asarray(Image.open(os.path.join(DATA, 'masks_b.png')))[..., 0] > 128
    cnts, _ = cv2.findContours(scm_o.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted([c for c in cnts if cv2.contourArea(c) * mpo ** 2 > 300], key=lambda c: c[:, 0, 0].mean())
    basins = []; dig = np.zeros_like(P); bord = np.full_like(P, -1.0)
    for k, c in enumerate(cnts):
        loc = (cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(float) - [W / 2, H / 2]) * mpo
        m = np.zeros((dh, dw), np.uint8); cv2.fillPoly(m, [np.round(to_d(loc)).astype(np.int32)], 1); m = m.astype(bool)
        if m.sum() < 4: continue
        ring = ndi.binary_dilation(m, iterations=5) & ~ndi.binary_dilation(m, iterations=1)
        rim = float(np.median(P[ring]))
        bowl = rim - np.minimum(ndi.distance_transform_edt(m) * mpd / 7.0, 1.0) * 3.2      # ~1:2 side slopes, 3.2 m deep
        Pb = np.where(m, np.minimum(P, bowl), P)
        o = k / max(len(cnts) - 1, 1)
        dig = np.maximum(dig, np.where(m, np.maximum(rim - Pb, 0), 0)); bord[ndi.binary_dilation(m, iterations=2)] = o
        P = np.where(m, rim, P)
        basins.append({'pts': loc.round(2).tolist(), 'rim_m': rim, 'bottom_m': float(Pb[m].min()), 'pool_m': rim - 0.7, 'order': o})
    json.dump(basins, open(os.path.join(DATA, 'basins.json'), 'w'))
    dig = ndi.gaussian_filter(dig, 1.0)

    nz = round(MESH_NX * dh / dw)
    zf = (nz / dh, MESH_NX / dw)
    Em = ndi.zoom(E, zf, order=1).astype(np.float32)
    Pm = ndi.zoom(P, zf, order=1).astype(np.float32)          # graded surface before the basins are dug
    Dm = ndi.zoom(dig, zf, order=1).astype(np.float32)        # basin dig depth (m)
    Bm = ndi.zoom(bord, zf, order=0).astype(np.float32)       # basin order 0..1, -1 = none
    with open(os.path.join(DATA, 'terrain.bin'), 'wb') as f:
        for arr in (Em, Pm, Dm, Bm): f.write(arr.tobytes())
    bpts = np.asarray(dwg['boundary'])
    tj = {'nx': MESH_NX, 'nz': nz, 'width_m': grid['width_m'], 'height_m': grid['height_m'],
          'emin': float(Em.min()), 'emax': float(Em.max()), 'centroid': area_centroid(bpts),
          'p_minus_e_median_m': float(np.median(diff)),
          'cut_m3': float(np.clip(E - P, 0, None).sum() * mpd ** 2), 'fill_m3': float(np.clip(P - E, 0, None).sum() * mpd ** 2)}
    json.dump(tj, open(os.path.join(DATA, 'terrain.json'), 'w'), indent=1)

    # ---- glow masks (ortho grid) ----
    zs = [c['z_ft'] for c in dwg['contours']]; z0, z1 = min(zs), max(zs)
    R = np.zeros((H, W), np.uint8); G = np.zeros((H, W), np.uint8); B = np.zeros((H, W), np.uint8)
    for c in sorted(dwg['contours'], key=lambda c: c['major']):
        q = np.round(to_o(c['pts'])).astype(np.int32)
        cv2.polylines(R, [q], False, 255 if c['major'] else 130, 2 if c['major'] else 1, cv2.LINE_AA)
        cv2.polylines(G, [q], False, int(255 * (c['z_ft'] - z0) / max(z1 - z0, 1)), 3, cv2.LINE_8)
    for v in dwg['centerlines']:
        cv2.polylines(B, [np.round(to_o(v)).astype(np.int32)], False, 255, 2, cv2.LINE_AA)
    Image.fromarray(np.dstack([R, G, B]), 'RGB').save(os.path.join(DATA, 'masks_d.png'))
    # centreline draw order: distance along the centreline raster from where it meets the property line
    from collections import deque
    cl = B > 60
    edge = np.zeros((H, W), np.uint8); cv2.polylines(edge, [np.round(to_o(dwg['boundary'])).astype(np.int32)], True, 1, 25)
    order = np.full((H, W), np.inf, np.float32); q = deque()
    for y, x in zip(*np.nonzero(cl & (edge > 0))): order[y, x] = 0; q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and cl[yy, xx] and order[yy, xx] == np.inf:
                    order[yy, xx] = order[y, x] + 1; q.append((yy, xx))
    fin = np.isfinite(order); o8 = np.full((H, W), 255, np.uint8)
    if fin.any(): o8[fin] = (order[fin] / order[fin].max() * 250).astype(np.uint8)
    o8 = ndi.grey_erosion(o8, size=3)
    Image.fromarray(np.dstack([o8, o8, o8]), 'RGB').save(os.path.join(DATA, 'masks_e.png'))
    print('centreline pixels', int(cl.sum()), 'reached from the entrances', int(fin.sum()))
    # stripes: each DWG centreline resampled every 2 m with its draw order (from the raster above)
    o8n = ndi.grey_erosion(o8, size=7)
    stripes = []
    for v in dwg['centerlines']:
        v = np.asarray(v, float); Ls = np.r_[0, np.cumsum(np.hypot(*np.diff(v, axis=0).T))]
        if Ls[-1] < 8: continue
        sx = np.arange(0, Ls[-1], 2.0)
        q = np.c_[np.interp(sx, Ls, v[:, 0]), np.interp(sx, Ls, v[:, 1])]
        pi = np.clip(np.round(to_o(q)).astype(int), 0, [W - 1, H - 1])
        ordv = o8n[pi[:, 1], pi[:, 0]] / 250.0
        stripes.append(np.c_[q, np.minimum(ordv, 1.0)].round(3).tolist())
    json.dump(stripes, open(os.path.join(DATA, 'stripes.json'), 'w'))
    # the existing lake as a water surface (PDF lake fill), at the median existing ground level inside it
    lake_o = np.asarray(Image.open(os.path.join(DATA, 'masks_b.png')))[..., 1] > 128
    lc, _ = cv2.findContours(lake_o.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lakes = []
    for c in sorted(lc, key=cv2.contourArea, reverse=True)[:1]:
        loc = (cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(float) - [W / 2, H / 2]) * mpo
        m = np.zeros((dh, dw), np.uint8); cv2.fillPoly(m, [np.round(to_d(loc)).astype(np.int32)], 1)
        lakes.append({'pts': loc.round(2).tolist(), 'level_m': float(np.percentile(E[m.astype(bool)], 60))})
    json.dump(lakes, open(os.path.join(DATA, 'lake.json'), 'w'))
    print('stripes', len(stripes), 'lake level', [round(l['level_m'], 1) for l in lakes])
    mc = np.asarray(Image.open(os.path.join(DATA, 'masks_c.png'))).copy()
    line = np.zeros((H, W), np.uint8); cv2.polylines(line, [np.round(to_o(dwg['boundary'])).astype(np.int32)], True, 255, 3, cv2.LINE_AA)
    mc[..., 1] = line
    Image.fromarray(mc, 'RGB').save(os.path.join(DATA, 'masks_c.png'))

    # ---- trees: existing canopy from the imagery (cleared inside the disturbed area), new street trees ----
    o = np.asarray(Image.open(os.path.join(DATA, 'ortho.jpg')).convert('RGB')).astype(np.float32) / 255
    lum = o @ [0.3, 0.59, 0.11]
    canopy = ndi.uniform_filter(((o[..., 1] > o[..., 0] * 1.02) & (lum < 0.30)).astype(np.float32), 9) > 0.6
    soil = np.asarray(Image.open(os.path.join(DATA, 'masks_a.png')))[..., 0] / 255.0
    cen = bpts.mean(0)
    old = []
    for gz in np.arange(-H / 2 * mpo + 4, H / 2 * mpo - 4, 7.0):
        for gx in np.arange(-W / 2 * mpo + 4, W / 2 * mpo - 4, 7.0):
            x, z = gx + rng.uniform(-2.5, 2.5), gz + rng.uniform(-2.5, 2.5)
            if np.hypot(x - cen[0], z - cen[1]) > 900: continue
            px, py = int(x / mpo + W / 2), int(z / mpo + H / 2)
            if 0 <= px < W and 0 <= py < H and canopy[py, px]:
                old.append([round(x, 1), round(z, 1), round(float(rng.uniform(11, 19)), 1), int(soil[py, px] > 0.5)])
    new = []
    for v in dwg['centerlines']:
        v = np.asarray(v); L = np.r_[0, np.cumsum(np.hypot(*np.diff(v, axis=0).T))]
        for s in np.arange(6, L[-1], 15.0):
            x, z = np.interp(s, L, v[:, 0]), np.interp(s, L, v[:, 1])
            i = min(np.searchsorted(L, s), len(v) - 1); t = v[i] - v[max(i - 1, 0)]; n = np.array([-t[1], t[0]]) / (np.hypot(*t) + 1e-9)
            for side in (-1, 1):
                q = np.array([x, z]) + n * side * 8.5
                new.append([round(float(q[0]), 1), round(float(q[1]), 1), round(float(rng.uniform(6, 9)), 1)])
    json.dump({'old': old, 'new': new}, open(os.path.join(DATA, 'trees.json'), 'w'))
    print('basins', len(basins), [round(b['rim_m'] - b['bottom_m'], 1) for b in basins])
    print('buildings', len(out), 'trees old', len(old), 'cleared', sum(t[3] for t in old), 'new', len(new),
          'cut %.0f m3 fill %.0f m3' % (tj['cut_m3'], tj['fill_m3']))


if __name__ == '__main__':
    main()
