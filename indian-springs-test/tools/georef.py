"""Place the master-plan sheet on the site grid: find rotation + shift by matching the plan's aerial backdrop
against data/ortho.jpg (edge images, FFT cross-correlation). Scale is fixed by the sheet: 1" = 150' at 150 dpi
-> 1 plan pixel = 1 ft = 0.3048 m.

writes data/plan_georef.json  {scale, theta_deg, tx, ty, score, matrix}  (matrix: plan px -> ortho px, 2x3 affine)
       data/plan_check.jpg     plan blended over the imagery, for a visual check
"""
import json, math, os, sys

import numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, 'data')
PLAN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'plan', 'hi-1.png')
# map frame on the 150-dpi sheet (excludes border, title block); white legend box blanked
FRAME = (120, 90, 5040, 3555)
LEGEND = (4560, 3120, 5070, 3570)


def edges(img):
    g = np.asarray(img.convert('L').filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    m = np.hypot(gx, gy)
    return np.log1p(m)


def main():
    grid = json.load(open(os.path.join(DATA, 'grid.json')))
    ortho = Image.open(os.path.join(DATA, 'ortho.jpg'))
    W, H = ortho.size
    scale = 0.3048 / grid['ground_m_per_px_ortho']
    plan = Image.open(PLAN).convert('RGB')
    a = np.asarray(plan).copy()
    x0, y0, x1, y1 = LEGEND
    a[y0:y1, x0:x1] = 255
    plan = Image.fromarray(a).crop(FRAME)
    small = plan.resize((round(plan.width * scale), round(plan.height * scale)), Image.LANCZOS)

    eo = edges(ortho); eo -= eo.mean()
    N = 4096
    FO = np.fft.rfft2(eo, s=(N, N))

    def score(theta):
        rot = small.rotate(theta, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))
        mask = np.asarray(small.convert('L').point(lambda v: 255).rotate(theta, expand=True), dtype=np.float32) > 0
        ep = edges(rot); ep[~mask] = 0; ep[mask] -= ep[mask].mean()
        FP = np.fft.rfft2(ep, s=(N, N))
        cc = np.fft.irfft2(FO * np.conj(FP), s=(N, N))
        k = np.argmax(cc); dy, dx = np.unravel_index(k, cc.shape)
        dy = dy - N if dy > N // 2 else dy
        dx = dx - N if dx > N // 2 else dx
        peak = cc.flat[k] / (np.linalg.norm(eo) * np.linalg.norm(ep) + 1e-9)
        return peak, dx, dy, rot.size

    best = None
    for theta in [t / 4 for t in range(-12, 13)]:
        r = score(theta)
        if best is None or r[0] > best[1][0]:
            best = (theta, r)
    t0 = best[0]
    for theta in [t0 + d / 20 for d in range(-5, 6)]:
        r = score(theta)
        if r[0] > best[1][0]:
            best = (theta, r)
    theta, (peak, dx, dy, (rw, rh)) = best
    dx, dy = int(dx), int(dy)
    # affine plan(frame-cropped, full-res) px -> ortho px: scale, rotate about the small image centre (PIL rotates CCW)
    cx, cy = small.width / 2, small.height / 2
    th = math.radians(theta)
    c, s = math.cos(th), math.sin(th)
    # PIL rotate(theta) with expand: point p (rel. centre) -> R(-theta) in image coords (y down) then + new centre
    def plan_to_ortho(u, v):
        x, y = (u - FRAME[0]) * scale - cx, (v - FRAME[1]) * scale - cy
        xr, yr = c * x + s * y, -s * x + c * y
        return xr + rw / 2 + dx, yr + rh / 2 + dy
    o = plan_to_ortho(0, 0); ex = plan_to_ortho(1, 0); ey = plan_to_ortho(0, 1)
    M = [[ex[0] - o[0], ey[0] - o[0], o[0]], [ex[1] - o[1], ey[1] - o[1], o[1]]]
    out = {'scale': scale, 'theta_deg': theta, 'tx': dx, 'ty': dy, 'score': float(peak), 'matrix': M,
           'frame': FRAME, 'note': '1 plan px (150 dpi) = 1 ft; matrix maps full-sheet plan px to ortho px'}
    json.dump(out, open(os.path.join(DATA, 'plan_georef.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))

    # visual check: warp plan onto ortho grid with the inverse affine
    A = np.array([[M[0][0], M[0][1], M[0][2]], [M[1][0], M[1][1], M[1][2]], [0, 0, 1]])
    Ai = np.linalg.inv(A)
    full = Image.open(PLAN).convert('RGB')
    warped = full.transform((W, H), Image.AFFINE, data=tuple(Ai[:2].flatten()), resample=Image.BILINEAR,
                            fillcolor=(0, 0, 0))
    chk = Image.blend(ortho.convert('RGB'), warped, 0.5)
    chk.resize((W // 2, H // 2)).save(os.path.join(DATA, 'plan_check.jpg'), quality=88)


if __name__ == '__main__':
    main()
