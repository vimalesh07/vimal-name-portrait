"""
VIMAL - a black & white portrait made only of my name, in 33 languages.

    pip install -r requirements.txt
    python vimal_reel.py              -> vimal_reel.mp4  (1080x1920, 30 fps)
    python vimal_reel.py --still      -> vimal_portrait.png (high resolution)
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import uharfbuzz as hb
from numba import njit

# ------------------------------------------------------------ SETTINGS
W, H, FPS = 1080, 1920, 30
PH = 1190                   # portrait on top, code panel below this line
HI = 5                      # portrait is drawn 5x bigger, so zooming stays sharp
WORD_SIZE = 0.76            # 0.8 = smaller and more words, 1.3 = bigger and fewer
ZOOM = 6.2                  # how close the camera starts

# when each part of me is written (seconds: first word lands, last word lands)
EYE, FACE = (4.2, 10.5), (9.0, 23.5)
HAIR, SHIRT = (20.5, 32.0), (29.5, 41.0)
CAMERA = (8.0, 31.0)        # slow pull back
T_FULL, T_END = 41.0, 48.0

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

# (my name, font, language)
NAMES = [
    ("விமல்", "Tamil", "Tamil"), ("𑀯𑀺𑀫𑀮", "Brahmi", "Brahmi"),
    ("विमल", "Devanagari", "Hindi"), ("విమల్", "Telugu", "Telugu"),
    ("വിമൽ", "Malayalam", "Malayalam"), ("ವಿಮಲ್", "Kannada", "Kannada"),
    ("বিমল", "Bengali", "Bengali"), ("ヴィマル", "CJK", "Japanese"),
    ("વિમલ", "Gujarati", "Gujarati"), ("فيمال", "Arabic", "Arabic"),
    ("ਵਿਮਲ", "Gurmukhi", "Punjabi"), ("Вимал", "", "Russian"),
    ("ବିମଲ", "Oriya", "Odia"), ("维马尔", "CJK", "Chinese"),
    ("විමල්", "Sinhala", "Sinhala"), ("Βιμάλ", "", "Greek"),
    ("विमलः", "Devanagari", "Sanskrit"), ("วิมล", "Thai", "Thai"),
    ("ومل", "NotoNastaliqUrdu", "Urdu"), ("វិមល", "Khmer", "Khmer"),
    ("וימל", "Hebrew", "Hebrew"), ("ဝိမလ", "Myanmar", "Burmese"),
    ("ვიმალ", "Georgian", "Georgian"), ("བི་མ་ལ", "NotoSerifTibetan", "Tibetan"),
    ("ቪማል", "Ethiopic", "Amharic"), ("ວິມົນ", "Lao", "Lao"),
    ("Վիմալ", "Armenian", "Armenian"), ("ᱵᱤᱢᱟᱞ", "OlChiki", "Santali"),
    ("ꯚꯤꯃꯜ", "MeeteiMayek", "Manipuri"), ("Вімал", "", "Ukrainian"),
    ("ꦮꦶꦩꦭ꧀", "Javanese", "Javanese"), ("ވިމަލް", "Thaana", "Dhivehi"),
    ("Vimal", "", "English"),
]

# The code typed at the bottom: (second it starts typing, line)
CODE = [
    (0.3, "me = cut_out('vimal.png')"),
    (1.3, f"names = translate('Vimal', {len(NAMES)})"),
    (2.4, "let_it_snow(names)"),
    (3.6, ""),
    (3.7, "# 1. my eye"),
    (4.6, "camera.zoom(eye)"),
    (5.8, "for name in names:"),
    (7.0, "    name.follow(eye.lines)"),
    (8.8, ""),
    (8.9, "# 2. my face"),
    (9.8, "camera.pull_back(slowly)"),
    (11.6, "for name in names:"),
    (13.0, "    name.follow(face.curves)"),
    (15.2, "    name.ink = black_white(me)"),
    (17.6, "    name.fall_like(snow)"),
    (19.8, ""),
    (20.0, "# 3. my hair"),
    (21.4, "for name in names:"),
    (23.0, "    name.follow(hair.strands)"),
    (25.8, "    name.fall_like(snow)"),
    (28.8, ""),
    (29.0, "# 4. my shirt"),
    (30.4, "for name in names:"),
    (32.2, "    name.follow(shirt.folds)"),
    (35.0, "    name.fall_like(snow)"),
    (38.2, ""),
    (38.6, "# every pixel is my name"),
    (40.6, "show('Vimal')"),
]


# ------------------------------------------------------------ TEXT
_fonts, _glyph_cache = {}, {}


def font(script):
    if script not in _fonts:
        name = {"CJK": "NotoSansCJK-Subset.otf", "MONO": "Mono.ttf"}.get(
            script, f"{script}-Bold.ttf" if script.startswith("Noto")
            else f"NotoSans{script}-Bold.ttf")
        face = hb.Face(hb.Blob.from_file_path(str(ASSETS / "fonts" / name)))
        _fonts[script] = (hb.Font(face), face.upem)
    return _fonts[script]


def outline(text, script):
    """Shape text properly (joins, vowel signs, right-to-left) -> polygons."""
    f, upem = font(script)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(f, buf)
    polys, cur, pen = [], [], [0.0, 0.0]
    k = np.linspace(0, 1, 7)[1:, None]

    def pt(x, y):
        return np.array([x + pen[0], y + pen[1]], float)

    def move(x, y, _):
        cur.append(pt(x, y))

    def line(x, y, _):
        cur.append(pt(x, y))

    def quad(a, b, x, y, _):
        p, q, r = cur[-1], pt(a, b), pt(x, y)
        cur.extend((1-k)**2*p + 2*k*(1-k)*q + k*k*r)

    def cubic(a, b, c, d, x, y, _):
        p, q, r, s = cur[-1], pt(a, b), pt(c, d), pt(x, y)
        cur.extend((1-k)**3*p + 3*k*(1-k)**2*q + 3*k*k*(1-k)*r + k**3*s)

    def close(_):
        polys.append(np.array(cur))
        cur.clear()

    df = hb.DrawFuncs()
    df.set_move_to_func(move)
    df.set_line_to_func(line)
    df.set_quadratic_to_func(quad)
    df.set_cubic_to_func(cubic)
    df.set_close_path_func(close)
    x = y = 0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        pen[0], pen[1] = x + pos.x_offset, y + pos.y_offset
        f.draw_glyph(info.codepoint, df, None)
        x, y = x + pos.x_advance, y + pos.y_advance
    return [p / upem * [1, -1] for p in polys], x / upem


def raster(polys, x0, y0, w, h, scale, ss=4):
    """Polygons -> antialiased 8-bit mask."""
    m = np.zeros((h * ss, w * ss), np.uint8)
    if polys:
        pts = [np.round((p * scale - [x0, y0]) * ss * 16).astype(np.int32) for p in polys]
        cv2.fillPoly(m, pts, 255, cv2.LINE_8, 4)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)


def word_mask(text, script, height):
    """A word trimmed to its ink and scaled to an exact height."""
    polys, _ = outline(text, script)
    allp = np.vstack(polys)
    lo, hi = allp.min(0), allp.max(0)
    s = height / (hi[1] - lo[1])
    return raster(polys, lo[0]*s, lo[1]*s, int(np.ceil((hi[0]-lo[0])*s)) + 1,
                  int(np.ceil(height)), s)


# ------------------------------------------------------------ PACKING
@njit(cache=True)
def pack(cosf, sinf, size, mask, spr, soff, sw, sh, order, seeds, passes, hi, cap):
    """Lay words end to end along the flow lines, row against row, no overlaps.
    Three passes: normal words, then smaller ones into whatever gaps are left."""
    HH, WW = mask.shape[0] * hi, mask.shape[1] * hi
    occ = np.zeros((HH // 2 + 1, WW // 2 + 1), np.uint8)
    data = np.empty(cap, np.uint8)
    info = np.empty((90000, 6), np.int64)
    n = off = oi = 0
    path = np.empty((6000, 4), np.float64)
    tmp = np.zeros((900, 900), np.float32)
    for fac in passes:
        Q = np.empty((900000, 4), np.float64)
        qh = qt = 0
        for s in range(len(seeds) + 1):
            if s:
                x, y = seeds[s - 1]
                if occ[int(y) // 2, int(x) // 2]:
                    continue
                Q[qt] = (x, y, 1.0, 0.0)
                qt += 1
            elif n == 0:
                Q[qt] = (seeds[0, 0], seeds[0, 1], 1.0, 0.0)
                qt += 1
            while qh < qt:
                x, y, dx, dy = Q[qh]
                qh += 1
                if dx < -0.15:
                    dx, dy = -dx, -dy
                # slide back along the flow first, so a line starts where the last one ended
                bx_, by_, bux, buy = x, y, -dx, -dy
                for i in range(100000):
                    if not (0 <= bx_ < WW and 0 <= by_ < HH):
                        break
                    iy, ix = int(by_)//hi, int(bx_)//hi
                    if mask[iy, ix] < 90:
                        break
                    h = size[iy, ix] * hi * fac
                    c, s_ = cosf[iy, ix], sinf[iy, ix]
                    if c * bux + s_ * buy < 0:
                        c, s_ = -c, -s_
                    bux, buy = 0.93*bux + 0.07*c, 0.93*buy + 0.07*s_
                    m = np.sqrt(bux*bux + buy*buy) + 1e-9
                    bux, buy = bux/m, buy/m
                    if bux > 0.2 or i > 60 * h:
                        break
                    ok = True
                    for v in (-0.40, -0.2, 0.0, 0.2, 0.40):
                        qx, qy = int(bx_ - buy*v*h)//2, int(by_ + bux*v*h)//2
                        if not (0 <= qx < occ.shape[1] and 0 <= qy < occ.shape[0]) or occ[qy, qx]:
                            ok = False
                            break
                    if not ok:
                        break
                    x, y, dx, dy = bx_, by_, -bux, -buy
                    bx_ += bux
                    by_ += buy
                while True:                              # one line of words
                    if not (0 <= x < WW and 0 <= y < HH) or mask[int(y)//hi, int(x)//hi] < 90:
                        break
                    h = size[int(y)//hi, int(x)//hi] * hi * fac
                    # how much free line is ahead?
                    far = int(8 * h)
                    px, py, ux, uy = x, y, dx, dy
                    free = inside = 0
                    for i in range(far):
                        if not (0 <= px < WW and 0 <= py < HH):
                            break
                        iy, ix = int(py)//hi, int(px)//hi
                        c, s_ = cosf[iy, ix], sinf[iy, ix]
                        if c * ux + s_ * uy < 0:
                            c, s_ = -c, -s_
                        ux, uy = 0.93*ux + 0.07*c, 0.93*uy + 0.07*s_
                        m = np.sqrt(ux*ux + uy*uy) + 1e-9
                        ux, uy = ux/m, uy/m
                        if ux < -0.2:                    # never upside down
                            break
                        ok = True
                        for v in (-0.40, -0.2, 0.0, 0.2, 0.40):
                            qx, qy = int(px - uy*v*h)//2, int(py + ux*v*h)//2
                            if not (0 <= qx < occ.shape[1] and 0 <= qy < occ.shape[0]) or occ[qy, qx]:
                                ok = False
                                break
                        if not ok:
                            break
                        path[i] = (px, py, ux, uy)
                        free = i + 1
                        inside += mask[iy, ix] > 90
                        px += ux
                        py += uy
                    # pick the next name; near an obstacle pick one that fits exactly
                    pick, stretch, best = -1, 1.0, 9.0
                    for attempt in range(len(sw)):
                        k = order[(oi + attempt) % len(order)]
                        w = sw[k] * h / sh
                        if free == far or free - w > 2.1 * h:
                            if w <= free:
                                pick, stretch = attempt, 1.0
                                break
                            continue
                        st = free / w
                        if 0.74 < st < 1.35 and abs(np.log(st)) < best:
                            best, pick, stretch = abs(np.log(st)), attempt, st
                    if pick < 0:
                        break
                    k = order[(oi + pick) % len(order)]
                    steps = max(int(sw[k] * h / sh * stretch), 2)
                    if inside < 0.5 * steps:
                        break
                    a, b = oi % len(order), (oi + pick) % len(order)
                    order[a], order[b] = order[b], order[a]
                    px, py = path[steps-1, 0], path[steps-1, 1]
                    ux, uy = path[steps-1, 2], path[steps-1, 3]
                    oi += 1
                    # draw the bent word
                    r = h / 2 + 2
                    x0 = int(max(path[:steps, 0].min() - r, 0))
                    y0 = int(max(path[:steps, 1].min() - r, 0))
                    x1 = int(min(path[:steps, 0].max() + r, WW - 2)) + 1
                    y1 = int(min(path[:steps, 1].max() + r, HH - 2)) + 1
                    bw, bh = x1 - x0 + 1, y1 - y0 + 1
                    if bw > 899 or bh > 899 or off + bw*bh > cap or n >= 90000 or qt > 899000:
                        break
                    tmp[:bh, :bw] = 0
                    sc = sh / h
                    nv = int(h * 2)
                    for i2 in range(steps * 2):
                        p = path[i2 // 2]
                        f = 0.5 * (i2 % 2)
                        bx, by = p[0] + p[2]*f, p[1] + p[3]*f
                        cx = int(i2 * 0.5 * sc / stretch)
                        if cx >= sw[k]:
                            break
                        for j in range(nv):
                            v = (j + 0.5) / 2 - h/2
                            a = spr[soff[k] + int((v + h/2) * sc) * sw[k] + cx]
                            if a:
                                X, Y = bx - p[3]*v - x0, by + p[2]*v - y0
                                if X < 0 or Y < 0 or X >= bw-1 or Y >= bh-1:
                                    continue
                                ix, iy = int(X), int(Y)
                                fx, fy = X - ix, Y - iy
                                a = a * 0.27
                                tmp[iy, ix] += a*(1-fx)*(1-fy)
                                tmp[iy, ix+1] += a*fx*(1-fy)
                                tmp[iy+1, ix] += a*(1-fx)*fy
                                tmp[iy+1, ix+1] += a*fx*fy
                    for r_ in range(bh):
                        for c_ in range(bw):
                            mm = mask[min((y0+r_)//hi, mask.shape[0]-1), min((x0+c_)//hi, mask.shape[1]-1)]
                            data[off + r_*bw + c_] = int(min(tmp[r_, c_], 255.0) * mm / 255)
                    info[n] = (x0, y0, bw, bh, off, k)
                    n += 1
                    off += bw * bh
                    gap = 0.16 * h
                    for i in range(-int(gap), steps + int(gap)):
                        p = path[min(max(i, 0), steps-1)]
                        e = i - min(max(i, 0), steps-1)
                        for j in range(int(h * 1.04) + 1):
                            v = j - h * 0.52
                            qx = int(p[0] + p[2]*e - p[3]*v)//2
                            qy = int(p[1] + p[3]*e + p[2]*v)//2
                            if 0 <= qx < occ.shape[1] and 0 <= qy < occ.shape[0]:
                                occ[qy, qx] = 1
                    for i in (0, steps // 2):
                        p = path[i]
                        for sg in (1.0, -1.0):
                            Q[qt] = (p[0] - p[3]*sg*h*1.05, p[1] + p[2]*sg*h*1.05, p[2], p[3])
                            qt += 1
                    x, y = px + ux*(gap + 1), py + uy*(gap + 1)
                    dx, dy = ux, uy
    return info[:n].copy(), data[:off].copy()


# ------------------------------------------------------------ PORTRAIT
def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


class Portrait:
    def __init__(self):
        # your own photo stays on your computer; without it a made-up demo person is used
        kind = "" if (ASSETS / "person.png").exists() else "demo_"
        rgba = cv2.imread(str(ASSETS / f"{kind}person.png"), cv2.IMREAD_UNCHANGED)
        face = cv2.imread(str(ASSETS / f"{kind}face_mask.png"), 0)
        if rgba is None or face is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise SystemExit("assets needs person.png (transparent background) and face_mask.png")
        s = 1.38
        self.place = lambda x, y: np.array([540 + (x - 945) * s, 118 + (y - 85) * s])
        M = np.float32([[s, 0, 540 - 945*s], [0, s, 118 - 85*s]])
        put = lambda im: cv2.warpAffine(im, M, (W, PH), flags=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(put(rgba[..., :3]), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        person = put(rgba[..., 3])
        face = cv2.min(put(face), person)
        self.person, f = person, face / 255.0

        # black & white tone, with the fine detail pulled forward
        local = cv2.createCLAHE(2.4, (10, 10)).apply((gray*255).astype(np.uint8)) / 255.0
        g = np.float32(0.45 * gray + 0.55 * local)
        g = np.clip(g + 0.9 * (g - blur(g, 4)), 0, 1)
        body = 0.13 + 1.05 * g
        lum = gray + 1.1 * (gray - blur(gray, 2.6)) + 0.45 * (gray - blur(gray, 24))
        skin = 0.045 + 2.6 * np.clip(lum, 0, 1) ** 1.12
        skin = np.where(skin > 0.7, 0.7 + 0.3 * np.tanh((skin - 0.7) / 0.3), skin)
        tone = body * (1 - f) + skin * f
        tone *= np.clip((PH + 10 - np.arange(PH)) / 110, 0, 1)[:, None]
        tone = (np.clip(tone, 0, 1) * 255).astype(np.uint8)
        self.tone = cv2.resize(tone, (W*HI, PH*HI), interpolation=cv2.INTER_CUBIC)

        # flow: follow edges, strands and folds; curve gently where it is smooth
        def tensor(img, inner, outer):
            b = blur(np.float32(img), inner)
            gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)
            a, b2, t = blur(gx*gx - gy*gy, outer), blur(2*gx*gy, outer), blur(gx*gx + gy*gy, outer)
            return -a, -b2, t
        a1, b1, t1 = tensor(g, 1.6, 6)
        w1 = t1 / (t1 + np.percentile(t1[person > 128], 45)) / (t1 + 1e-6)
        a2, b2, t2 = tensor(person / 255.0, 12, 30)
        w2 = 0.5 * (1 - f) / (t2 + 1e-5)
        X = (np.arange(W)[None] - self.place(960, 0)[0]) / 300
        th = np.repeat(np.float32(np.radians(-13) + 0.42 * np.clip(X, -1.3, 1.3)), PH, 0)
        w3 = 0.42 * f + 0.10
        A = blur(np.float32(a1*w1 + a2*w2 + np.cos(2*th)*w3), 3.5)
        B = blur(np.float32(b1*w1 + b2*w2 + np.sin(2*th)*w3), 3.5)
        ang = 0.5 * np.arctan2(B, A)

        # small words where there is detail, larger where it is calm
        busy = blur(np.abs(gray - blur(gray, 3)).astype(np.float32), 7)
        busy = np.clip(busy / 0.045, 0, 1)
        head = blur(np.float32(np.arange(PH)[:, None] < self.place(0, 690)[1]) *
                    np.ones((1, W), np.float32), 25)
        size = f * (5.3 - 1.7*busy) + (1 - f) * (head * (6.0 - 1.5*busy) + (1-head) * (7.6 - 2.0*busy))
        size = np.float32(size * WORD_SIZE)

        SH = 34
        sprites = [word_mask(t, s_, SH) for t, s_, _ in NAMES]
        sw = np.array([a.shape[1] for a in sprites])
        soff = np.r_[0, np.cumsum([a.size for a in sprites])[:-1]]
        rng = np.random.default_rng(11)
        order = np.concatenate([rng.permutation(len(NAMES)) for _ in range(300)])
        self.eye = self.place(990, 393)
        yy, xx = np.mgrid[2:PH*HI-2:9, 2:W*HI-2:9]
        seeds = np.c_[xx.ravel(), yy.ravel()].astype(float)
        seeds = seeds[person[(seeds[:, 1]//HI).astype(int), (seeds[:, 0]//HI).astype(int)] > 90]
        d = np.hypot(*(seeds - self.eye * HI).T)
        seeds = seeds[np.argsort(d // 60, kind="stable")]
        self.info, self.data = pack(
            np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32), size, person,
            np.concatenate([a.ravel() for a in sprites]), soff, sw, SH, order, seeds,
            np.array([1.0, 0.74, 0.54, 0.4]), HI, 400_000_000)
        self.schedule(rng, face)

    def schedule(self, rng, face):
        """Eye first, then face, hair and shirt, in step with the code."""
        n = len(self.info)
        c = (self.info[:, :2] + self.info[:, 2:4] / 2) / HI
        ix, iy = np.clip(c[:, 0], 0, W-1).astype(int), np.clip(c[:, 1], 0, PH-1).astype(int)
        d = np.hypot(*(c - self.eye).T)
        on_face = face[iy, ix] > 127
        eye = on_face & (d < 135)
        hair = ~on_face & (c[:, 1] < self.place(0, 560)[1])
        land = np.zeros(n)
        for sel, (a, b), key in ((eye, EYE, d), (on_face & ~eye, FACE, d), (hair, HAIR, d),
                                 (~on_face & ~hair, SHIRT, c[:, 1] + 0.25 * abs(c[:, 0] - 560))):
            k = key[sel]
            u = (k - k.min()) / (np.ptp(k) + 1e-6)
            land[sel] = a + np.clip(u + rng.normal(0, 0.05, sel.sum()), 0, 1) * (b - a)
        self.fly = rng.uniform(2.6, 3.8, n)
        self.t0, self.t1 = land - self.fly, land
        self.rise = rng.uniform(150, 330, n) * HI
        self.sway = rng.uniform(-28, 28, n) * HI
        self.phase = rng.uniform(0, 6.28, n)

    def finished(self):
        out = np.zeros_like(self.tone)
        stamp(out, self.tone, self.info, self.data, np.arange(len(self.info)), 0.0)
        return out


@njit(cache=True)
def stamp(out, tone, info, data, ids, glow):
    """Words that have landed (glow > 0 lights them up)."""
    for i in ids:
        x, y, w, h, o, _ = info[i]
        for r in range(h):
            for c in range(w):
                a = data[o + r*w + c]
                if a:
                    t = int(tone[y+r, x+c])
                    if glow > 0:
                        v = int(a * (t + (min(255.0, 95 + t*1.5) - t) * glow)) // 255
                        out[y+r, x+c] = max(out[y+r, x+c], v)
                    else:
                        out[y+r, x+c] = min(out[y+r, x+c] + (a * t) // 255, 255)


@njit(cache=True, fastmath=True)
def flying(out, tone, info, data, ids, px, py, alpha, mix, x_lo, x_hi, y_lo, y_hi):
    """Words still in the air: white snow that takes its own shade as it lands."""
    HH, WW = out.shape
    for j in range(len(ids)):
        x, y, w, h, o, _ = info[ids[j]]
        X, Y = px[j], py[j]
        if X > x_hi or X + w < x_lo or Y > y_hi or Y + h < y_lo:
            continue
        ix, iy = int(np.floor(X)), int(np.floor(Y))
        fx, fy = X - ix, Y - iy
        m, al = mix[j], alpha[j] / 255
        for r in range(h):
            yy = iy + r
            if yy < 0 or yy >= HH - 1:
                continue
            for c in range(w):
                a = data[o + r*w + c]
                xx = ix + c
                if a == 0 or xx < 0 or xx >= WW - 1:
                    continue
                v = a * al * (205*(1-m) + tone[y+r, x+c]*m)
                out[yy, xx] = int(min(out[yy, xx] + v*(1-fx)*(1-fy), 255.0))
                out[yy, xx+1] = int(min(out[yy, xx+1] + v*fx*(1-fy), 255.0))
                out[yy+1, xx] = int(min(out[yy+1, xx] + v*(1-fx)*fy, 255.0))
                out[yy+1, xx+1] = int(min(out[yy+1, xx+1] + v*fx*fy, 255.0))


def smooth(a, b, t):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


# ------------------------------------------------------------ BACKGROUND SNOW
class Snow:
    """Dim names drifting behind me."""
    def __init__(self, n=80):
        rng = np.random.default_rng(3)
        self.items = []
        for i in range(n):
            depth = rng.uniform(0, 1)
            a = word_mask(*NAMES[i % len(NAMES)][:2], 10 + 22 * depth ** 2)
            self.items.append((cv2.copyMakeBorder(a, 1, 2, 1, 2, cv2.BORDER_CONSTANT),
                               rng.uniform(-60, W), rng.uniform(0, PH + 80),
                               20 + 34 * depth, rng.uniform(8, 26), rng.uniform(0, 6.28),
                               0.16 + 0.30 * depth))

    def draw(self, t, strength):
        out = np.zeros((PH, W), np.uint8)
        if strength <= 0:
            return out
        for a, x, y, v, sw, ph, b in self.items:
            X = x + sw * np.sin(t * 0.5 + ph)
            Y = (y + v * t) % (PH + 80) - 40
            ix, iy = int(np.floor(X)), int(np.floor(Y))
            h, w = a.shape
            s = cv2.warpAffine(a, np.float32([[1, 0, X-ix], [0, 1, Y-iy]]), (w, h))
            x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix+w, W), min(iy+h, PH)
            if x1 > x0 and y1 > y0:
                roi = out[y0:y1, x0:x1]
                cv2.max(roi, cv2.convertScaleAbs(s[y0-iy:y1-iy, x0-ix:x1-ix],
                                                 alpha=b*strength), dst=roi)
        return out


# ------------------------------------------------------------ LANGUAGE SPOTLIGHT
SPOT0 = 4.0
SPOT = (T_FULL + 3.2 - SPOT0) / len(NAMES)      # seconds per language


def spotlight(t):
    """Which language is lit right now, and how strongly."""
    i = int((t - SPOT0) // SPOT)
    if t < SPOT0 or i >= len(NAMES):
        return None, 0.0
    u = (t - SPOT0) / SPOT - i
    return i, float(smooth(0, 0.28, u) * (1 - smooth(0.76, 1.0, u)))


# ------------------------------------------------------------ CODE PANEL
class Panel:
    """Editor at the bottom; each block is typed while that part is written."""
    X, SIZE, LINE = 60, 33, 47
    TOP, ACTIVE = PH + 152, PH + 372            # code window, line being typed

    def __init__(self, total):
        self.total = total
        self.cw = outline("a", "MONO")[1] * self.SIZE
        self.rows = [self.render(s) for _, s in CODE]
        self.big = []
        for name, script, label in NAMES:
            a = word_mask(name, script, 50)
            if a.shape[1] > 330:
                a = cv2.resize(a, (330, int(a.shape[0]*330/a.shape[1])), interpolation=cv2.INTER_AREA)
            self.big.append((a, self.line(label, 34)))
        self.digits = {c: self.line(c, 25) for c in "0123456789, /names%"}
        bar = np.zeros((H - PH, W), np.uint8)
        cv2.line(bar, (0, 0), (W, 0), 70, 2)
        for i in range(3):
            cv2.circle(bar, ((68 + 30*i)*16, 34*16), 8*16, 105, -1, cv2.LINE_AA, 4)
        t = self.line("vimal.py", 25)
        bar[17:17+t.shape[0], 168:168+t.shape[1]] = cv2.convertScaleAbs(t, alpha=0.65)
        self.bar = bar

    @staticmethod
    def line(s, size):
        """One line of code font: (height 1.5 x size, baseline at 1.1 x size)."""
        polys, x = [], 0.0
        for ch in s:
            p, adv = outline(ch, "MONO")
            polys += [q + [x, 0] for q in p]
            x += adv
        return raster(polys, 0, -1.1*size, int(x*size) + 2, int(1.5*size), size)

    def render(self, s):
        img = self.line(s, self.SIZE) if s else np.zeros((int(1.5*self.SIZE), 2), np.uint8)
        shade = np.ones(img.shape[1], np.float32)
        if s.lstrip().startswith("#"):
            shade[:] = 0.55
        for word in ("for ", " in "):
            i = s.find(word)
            if i >= 0:
                shade[int(i*self.cw):int((i+len(word))*self.cw)] = 0.62
        return cv2.convertScaleAbs(img * shade)

    def draw(self, t, landed):
        out = self.bar.copy()
        cur = max(i for i, (s, _) in enumerate(CODE) if s <= max(t, CODE[0][0]))
        scroll = sum(float(smooth(s - 0.05, s + 0.45, t)) for s, _ in CODE[1:])
        for i, (start, s) in enumerate(CODE):
            y = self.ACTIVE - PH + (i - scroll) * self.LINE
            top = self.TOP - PH
            if i > cur or y < top - self.LINE or not s:
                if i != cur:
                    continue
            nxt = CODE[i+1][0] if i + 1 < len(CODE) else start + 2.2
            speed = max(13.0, len(s) / max(nxt - start - 0.35, 0.3))
            n = int(np.clip((t - start) * speed, 0, len(s)))
            a = self.rows[i][:, :int(round(n*self.cw)) + 1]
            level = (1.0 if i == cur else 0.62) * float(np.clip((y - top + 30) / 60, 0, 1))
            self.put(out, a, self.X, y, level)
            if i == cur and (n < len(s) or int(t*2) % 2 == 0):
                x, yy = int(self.X + n*self.cw) + 3, int(y)
                cv2.rectangle(out, (x, yy + 6), (x + 3, yy + 44), 255, -1)
        # language being lit in the portrait
        k, g = spotlight(t)
        if k is not None and g > 0:
            a, lab = self.big[k]
            self.put(out, a, self.X, 104 - a.shape[0]/2, g)
            self.put(out, lab, self.X + a.shape[1] + 30, 104 - lab.shape[0]*0.52, 0.62*g)
        # progress
        frac = landed / self.total
        y = 500
        cv2.rectangle(out, (self.X, y), (W - self.X - 1, y + 5), 48, -1)
        cv2.rectangle(out, (self.X, y), (self.X + int((W - 2*self.X - 1)*frac), y + 5), 235, -1)
        x = self.X
        for ch in f"{landed:,} / {self.total:,} names":
            self.put(out, self.digits[ch], x, y + 20, 0.6)
            x += self.cw * 25 / self.SIZE
        return out

    @staticmethod
    def put(img, a, x, y, level):
        ix, iy = int(x), int(np.floor(y))
        if y != iy:
            a = cv2.copyMakeBorder(a, 0, 1, 0, 0, cv2.BORDER_CONSTANT)
            a = cv2.warpAffine(a, np.float32([[1, 0, 0], [0, 1, y-iy]]), (a.shape[1], a.shape[0]))
        y0, y1 = max(iy, 0), min(iy + a.shape[0], img.shape[0])
        x1 = min(ix + a.shape[1], img.shape[1])
        if y1 > y0 and x1 > ix and level > 0:
            roi = img[y0:y1, ix:x1]
            cv2.max(roi, cv2.convertScaleAbs(a[y0-iy:y1-iy, :x1-ix], alpha=level), dst=roi)


# ------------------------------------------------------------ RENDER
class Film:
    def __init__(self):
        self.p = Portrait()
        n = len(self.p.info)
        self.snow, self.panel = Snow(), Panel(n)
        self.settled = np.zeros_like(self.p.tone)
        self.landed = np.zeros(n, bool)
        print(f"{n:,} names in the portrait")

    def camera(self, t):
        z = ZOOM ** (1 - float(smooth(*CAMERA, t)))
        z *= 1 - 0.10 * float(smooth(0, CAMERA[0] + 3, t)) * (z > 1) * min((z - 1) / 2, 1)
        full = np.array([W / 2, PH / 2])
        c = full + (self.p.eye - full) * (1 - 1/z) / (1 - 1/ZOOM)
        return z, c

    def portrait(self, t):
        p = self.p
        new = np.flatnonzero((p.t1 <= t) & ~self.landed)
        stamp(self.settled, p.tone, p.info, p.data, new, 0.0)
        self.landed[new] = True
        z, c = self.camera(t)
        half = np.array([W, PH]) / 2 / z
        lo, hi = (c - half)*HI - 8, (c + half)*HI + 8
        buf = self.settled.copy()
        k, g = spotlight(t)
        if g > 0:
            q = p.info
            lit = np.flatnonzero((q[:, 5] == k) & self.landed & (q[:, 0] < hi[0]) & (q[:, 1] < hi[1])
                                 & (q[:, 0] + q[:, 2] > lo[0]) & (q[:, 1] + q[:, 3] > lo[1]))
            stamp(buf, p.tone, p.info, p.data, lit, g)
        ids = np.flatnonzero((p.t0 < t) & (p.t1 > t))
        if len(ids):
            u = (t - p.t0[ids]) / p.fly[ids]
            left = (1 - u) ** 2.0
            px = p.info[ids, 0] + p.sway[ids]*np.sin(p.phase[ids] + 2.6*(1-u))*left**0.7
            py = p.info[ids, 1] - p.rise[ids]*left
            flying(buf, p.tone, p.info, p.data, ids, px, py,
                   np.clip(u/0.3, 0, 1) * (0.7 + 0.3*u**8), smooth(0.62, 1.0, u),
                   lo[0], hi[0], lo[1], hi[1])

        def view(img, s):
            m = z / s
            M = np.float32([[m, 0, W/2 - c[0]*z + (m-1)/2], [0, m, PH/2 - c[1]*z + (m-1)/2]])
            return cv2.warpAffine(img, M, (W, PH), flags=cv2.INTER_LINEAR)
        w = float(np.clip((z - 1.5) / 1.0, 0, 1))
        frame = view(buf, HI) if w > 0 else None
        if w < 1:
            small = view(cv2.resize(buf, (W*2, PH*2), interpolation=cv2.INTER_AREA), 2)
            frame = small if frame is None else cv2.addWeighted(frame, w, small, 1-w, 0)
        # tiny text looks darker from far away, so lift it as the camera pulls back
        frame = cv2.convertScaleAbs(frame, alpha=1 + 0.75 * (1 - w))
        s = self.snow.draw(t, float(smooth(0.2, 2.5, t)))
        behind = cv2.convertScaleAbs(view(p.person, 1), alpha=float(self.landed.mean())**0.5)
        return cv2.add(frame, cv2.multiply(s, 255 - behind, scale=1/255))

    def frame(self, t):
        top = self.portrait(t)
        out = np.vstack([top, self.panel.draw(t, int(self.landed.sum()))])
        a = float(smooth(-0.1, 0.5, t)) * (1 - float(smooth(T_END - 0.9, T_END, t)))
        return out if a >= 1 else cv2.convertScaleAbs(out, alpha=a)


def ffmpeg_path():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "vimal_reel.mp4"))
    ap.add_argument("--still", action="store_true", help="save only the finished portrait")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=int(T_END * FPS))
    a = ap.parse_args()
    if a.still:
        cv2.imwrite(str(HERE / "vimal_portrait.png"), Portrait().finished())
        return
    film = Film()
    enc = subprocess.Popen(
        [ffmpeg_path(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-vf", "scale=in_range=pc:out_range=tv", "-c:v", "libx264",
         "-preset", "medium", "-crf", "17", "-maxrate", "28M", "-bufsize", "40M",
         "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    for i in range(a.first, a.last):
        enc.stdin.write(film.frame(i / FPS).tobytes())
        if i % 60 == 0:
            print(f"{i}/{a.last}", flush=True)
    enc.stdin.close()
    enc.wait()
    print("saved", a.out)


if __name__ == "__main__":
    main()
