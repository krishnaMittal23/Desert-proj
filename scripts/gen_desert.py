#!/usr/bin/env python3
"""Generate the photo-realistic desert world.

usage: gen_desert.py [--seed N] [--targets K] [--force-textures]
writes models/desert_terrain, models/desert_veg (tiled vegetation), models/desert_far (horizon),
target models, worlds/desert.sdf, worlds/targets.json, worlds/world_info.json

Landscape: wind-shaped transverse dunes in patches, gravel plains (reg) between them, a dry riverbed (wadi)
with acacias and shrubs along its banks, flat cracked clay pans, rocky sandstone plateaus with boulders and
quiver trees, and a vehicle track from the helipad. Ground uses CC0 Poly Haven photo textures; plants and
rocks are Poly Haven Namaqualand scans (simplified for real-time use) plus procedural acacias and dry grass.
"""
import os, json, math, argparse, time
import numpy as np
from PIL import Image
from scipy import ndimage
from meshlib import Mesh
import gen_assets as GA
import forest_textures as FT
import forest_assets as FA
import desert_assets as DA

WS, MODELS, SRC = GA.WS, GA.MODELS, FT.SRC
SIZE, HEIGHT, N = 240.0, 24.0, 513
HALF = SIZE / 2
TILE = 30.0
NT = int(SIZE / TILE)
VEG_M = os.path.join(MODELS, "desert_veg", "meshes"); VEG_T = os.path.join(VEG_M, "tex")
TER = os.path.join(MODELS, "desert_terrain")
FAR_M = os.path.join(MODELS, "desert_far", "meshes")
BASE_XY = (-85.0, -85.0)

TRACK = [(-130, -96), (-85, -85), (-60, -72), (-35, -58), (-12, -44), (12, -30), (36, -14), (55, 8), (78, 24), (130, 36)]
PANS = [(-40, -14, 15), (36, 58, 13), (-64, 22, 11), (62, -28, 10)]
PLATEAUS = [(86, -82, 20, 14.0), (-98, 70, 18, 12.0), (96, 92, 14, 10.0)]   # rocky hills: x, y, radius, height (m)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def catmull(pts, step=0.5):
    P = np.asarray(pts, float); P = np.vstack([P[0], P, P[-1]]); out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        n = max(2, int(np.linalg.norm(p2 - p1) / step))
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.array(out)


def wadi_y(x):
    return 34 + 18 * np.sin(x / SIZE * 2 * np.pi + 1.1) + 7 * np.sin(x / SIZE * 2 * np.pi * 2.3 + 0.4)


# ----------------------------------------------------------------------------- terrain
class DesertTerrain:
    def __init__(self):
        n = N
        yy, xx = np.mgrid[0:n, 0:n] / (n - 1.0)
        X, Y = (xx - 0.5) * SIZE, (0.5 - yy) * SIZE
        self.X, self.Y = X, Y
        dyw = Y - wadi_y(X)
        self.wadi_d = np.abs(dyw)
        # track distance field
        tp = catmull(TRACK, 0.4)
        grid = np.ones((n, n), bool)
        cols = np.clip(np.round((tp[:, 0] / SIZE + 0.5) * (n - 1)).astype(int), 0, n - 1)
        rows = np.clip(np.round((0.5 - tp[:, 1] / SIZE) * (n - 1)).astype(int), 0, n - 1)
        grid[rows, cols] = False
        self.track_d = ndimage.distance_transform_edt(grid) * SIZE / (n - 1)
        dbase = np.hypot(X - BASE_XY[0], Y - BASE_XY[1])
        # clay pans
        pan = np.zeros_like(X)
        for cx, cy, r in PANS:
            dist = np.hypot(X - cx, Y - cy) + 6 * (GA.fbm(n, 4, seed=61) - 0.5)
            pan = np.maximum(pan, smoothstep(r, r - 6, dist))
        self.pan = pan
        # rocky plateaus (flat tops, steep eroded sides) and the scree around them
        # rocky hills (jebels): irregular, ridged, rock exposed on the steep upper parts, scree around the foot
        rock = np.zeros_like(X); scree = np.zeros_like(X); plate_h = np.zeros_like(X)
        warp = 12 * (GA.fbm(n, 5, seed=41) - 0.5) * 2
        ridge = 1 - np.abs(2 * GA.fbm(n, 6, seed=45) - 1)            # ridged noise: sharp crests and gullies
        for cx, cy, r, hgt in PLATEAUS:
            dist = np.hypot(X - cx, Y - cy) + warp
            p = smoothstep(r + 20, r - 10, dist)
            hill = hgt * p ** 1.4 * (0.55 + 0.75 * ridge)
            rock = np.maximum(rock, smoothstep(0.3, 0.75, p)); scree = np.maximum(scree, smoothstep(r + 24, r + 6, dist))
            plate_h = np.maximum(plate_h, hill)
        self.rock, self.scree = rock, scree
        # where dunes may grow (large connected dune field with gravel plains between)
        dmask = smoothstep(0.33, 0.52, GA.fbm(n, 5, seed=21))
        dmask *= 1 - np.exp(-(dyw / 22) ** 2)
        dmask *= 1 - 0.9 * np.exp(-(self.track_d / 11) ** 2)
        dmask *= 1 - pan
        dmask *= 1 - scree
        dmask *= smoothstep(18, 42, dbase)
        dmask *= smoothstep(HALF + 2, HALF - 10, np.maximum(np.abs(X), np.abs(Y)))
        self.dune = dmask
        # transverse dunes: gentle windward slope, steep slip face (wind from the west)
        def dune_profile(th, L, wseed, wcrest):
            w2 = 16 * (GA.fbm(n, 4, seed=wseed) - 0.5) * 2
            u = (X * math.cos(th) + Y * math.sin(th) + w2) / L
            p = u - np.floor(u)
            rise = (p / wcrest) ** 1.35                                     # long gentle windward slope
            fall = (1 - (p - wcrest) / (1 - wcrest)) ** 0.75                # short steep slip face
            return np.where(p < wcrest, rise, fall)
        prof = dune_profile(0.25, 38.0, 31, 0.8)
        prof2 = dune_profile(1.35, 23.0, 35, 0.7)                          # weaker cross-wind set breaks the regularity
        amp = 7.5 * dmask * (0.5 + 0.9 * GA.fbm(n, 4, seed=33))
        dunes = ndimage.gaussian_filter(amp * (prof + 0.28 * prof2), 0.7)   # keep crests sharp but anti-aliased
        self.crest = dmask * np.clip(prof - 0.85, 0, 1) / 0.15        # bright crest band for the bake
        base = 3.0 * GA.fbm(n, 6, seed=3) + 2.0 * np.exp(-((X - 30) ** 2 + (Y + 10) ** 2) / (2 * 70 ** 2))
        H = base + dunes + plate_h + 1.4 * rock * GA.fbm(n, 5, seed=43)
        H -= 2.2 * np.exp(-(dyw / 5.0) ** 2) + 1.1 * np.exp(-(dyw / 15.0) ** 2)
        H -= 0.5 * pan
        hb = float(H[int((0.5 - BASE_XY[1] / SIZE) * (n - 1)), int((BASE_XY[0] / SIZE + 0.5) * (n - 1))])
        wb = smoothstep(14, 6, dbase)
        H = H * (1 - wb) + hb * wb
        H -= H.min()
        if H.max() > HEIGHT - 0.5:
            H *= (HEIGHT - 0.5) / H.max()
        self.h = H / HEIGHT
        dx = SIZE / (n - 1)
        gx, gy = np.gradient(H, dx)
        self.slope_a = np.hypot(gx, gy)

    def sample(self, arr, x, y):
        n = N
        u = min(max((x / SIZE + 0.5) * (n - 1), 0), n - 1.001)
        v = min(max((0.5 - y / SIZE) * (n - 1), 0), n - 1.001)
        i, j = int(v), int(u); fu, fv = u - j, v - i
        return float(arr[i, j] * (1 - fu) * (1 - fv) + arr[i, j + 1] * fu * (1 - fv) + arr[i + 1, j] * (1 - fu) * fv + arr[i + 1, j + 1] * fu * fv)

    def z(self, x, y):
        return self.sample(self.h, x, y) * HEIGHT

    def slope(self, x, y, e=1.0):
        return max(abs(self.z(x + e, y) - self.z(x - e, y)), abs(self.z(x, y + e) - self.z(x, y - e))) / (2 * e)


def skirt_z(T, x, y):
    """Terrain beyond the detailed square: low dune swells and distant mesas fading into the horizon."""
    e = max(abs(x), abs(y)) - HALF
    edge = T.z(min(max(x, -HALF), HALF), min(max(y, -HALF), HALF))
    if e <= 0:
        return edge
    u = (x * math.cos(0.25) + y * math.sin(0.25)) / 46.0
    p = u - math.floor(u)
    dune = 5.0 * (p / 0.74 if p < 0.74 else (1 - p) / 0.26)
    mesa = 26 * max(0.0, math.sin(x / 150 + 0.7) * math.cos(y / 190 - 1.2) - 0.55) / 0.45
    far = 4 + dune * (0.6 + 0.4 * math.sin(y / 70)) + min(mesa, 1.0) * 16 * smoothstep(80, 260, e)
    w = smoothstep(0, 90, e)
    return float((1 - w) * edge + w * far)


# ----------------------------------------------------------------------------- textures
def _img(folder, stem):
    for ext in (".jpg", ".png"):
        p = os.path.join(SRC, "textures", folder, stem + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{folder}/{stem} (run scripts/fetch_assets.py)")


def build_textures(force=False):
    os.makedirs(VEG_T, exist_ok=True)
    jobs = [("dry_grass.png", lambda p: DA.dry_grass_atlas(p)),
            ("leaf_acacia.png", lambda p: FT.broadleaf_atlas(p, DA.ACACIA_PAL, 21, leaf_len=(30, 46), density=2.0)),
            ("net_desert.png", lambda p: FT.broadleaf_atlas(p, DA.NET_PAL, 22, leaf_len=(34, 56), density=1.3))]
    for fn, fnc in jobs:
        p = os.path.join(VEG_T, fn)
        if force or not os.path.exists(p):
            fnc(p); print("  texture", fn, flush=True)
    for fn, (stops, seed) in DA.CAMO.items():
        p = os.path.join(VEG_T, fn)
        if force or not os.path.exists(p):
            FT.camo_texture(p, stops, seed)
    for fn, col in (("plain_red.png", (205, 50, 38)), ("plain_blue.png", (40, 85, 195))):
        a = np.zeros((64, 64, 3), np.uint8); a[...] = col
        Image.fromarray(a).save(os.path.join(VEG_T, fn))


def plant_mats():
    return {"dry_grass": dict(tex="uri:tex/dry_grass.png", alpha=True, double=True, rough=0.95, cutoff=0.4),
            "leaf_acacia": dict(tex="uri:tex/leaf_acacia.png", alpha=True, double=True, rough=0.8, cutoff=0.45),
            "leaf_acacia_in": dict(tex="uri:tex/leaf_acacia.png", alpha=True, double=True, rough=0.9, cutoff=0.45, color=(0.6, 0.6, 0.55)),
            "bark_acacia": dict(color=(0.32, 0.27, 0.22), rough=0.95)}


# ----------------------------------------------------------------------------- terrain bake + mesh
def bake_terrain(T, shade_pts, R=4096):
    L = {}
    # (layer, photo texture, tile metres, warm tint, grade amount, brightness)
    for key, name, tile, amt, br in (
            ("dune", "aerial_sand", 7.0, 0.55, 0.98), ("sand", "sandy_gravel_02", 3.6, 0.3, 1.05),
            ("gravel", "gravelly_sand", 3.4, 0.3, 1.0), ("pan", "dry_ground_01", 4.2, 0.5, 1.05),
            ("wadi", "mud_cracked_dry_riverbed_002", 3.8, 0.25, 1.0), ("rock", "rock_face", 6.0, 0.2, 0.95),
            ("rock2", "rocky_terrain_03", 9.0, 0.2, 1.0), ("track", "red_sand", 3.6, 0.35, 1.18)):
        d = np.asarray(Image.open(_img(name, "diff")).convert("RGB"), np.float32)
        lum = d.mean(-1, keepdims=True)
        tint = np.array((1.0, 0.84, 0.62), np.float32); tint /= tint.mean()
        d = (1 - amt) * d + amt * lum * tint
        d = np.clip(d * br, 0, 255).astype(np.uint8)
        nn = np.asarray(Image.open(_img(name, "nor")).convert("RGB"))
        L[key] = (d, nn, tile)
    up = lambda a: np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((R, R), Image.BILINEAR))
    trk = up(np.clip(0.85 * np.exp(-(T.track_d / 1.2) ** 2) + 0.2 * np.exp(-(T.track_d / 2.4) ** 2), 0, 1))
    wadi = up(np.exp(-(T.wadi_d / 6.5) ** 2))
    steep = smoothstep(0.55, 0.95, T.slope_a)
    rockm = up(np.clip(np.maximum(T.rock * smoothstep(0.15, 0.5, T.slope_a + 0.2), steep * T.scree), 0, 1))
    scree = up(T.scree)
    pan = up(T.pan)
    dune = up(smoothstep(0.05, 0.35, T.dune))
    crest = up(T.crest)
    gvar = up(smoothstep(0.4, 0.62, GA.fbm(N, 5, seed=55)))
    rvar = up(smoothstep(0.45, 0.55, GA.fbm(N, 4, seed=57)))
    macro = up(0.88 + 0.24 * GA.fbm(N, 6, seed=56))
    # soft contact shadow under plants and rocks
    A = 1024; ao = np.ones((A, A), np.float32); px = A / SIZE
    for x, y, r, k in shade_pts:
        cx, cy = (x + HALF) * px, (HALF - y) * px
        rr = int(r * px * 1.8) + 2
        i0, i1 = max(0, int(cy) - rr), min(A, int(cy) + rr); j0, j1 = max(0, int(cx) - rr), min(A, int(cx) + rr)
        if i0 >= i1 or j0 >= j1:
            continue
        ii, jj = np.mgrid[i0:i1, j0:j1]
        d2 = ((ii - cy) ** 2 + (jj - cx) ** 2) / (r * px) ** 2
        ao[i0:i1, j0:j1] *= 1 - k * np.exp(-d2 * 1.6)
    ao = np.asarray(Image.fromarray(ao, "F").resize((R, R), Image.BILINEAR))
    out_d = np.zeros((R, R, 3), np.uint8); out_n = np.zeros((R, R, 3), np.uint8)
    xs = ((np.arange(R) + 0.5) / R - 0.5) * SIZE
    ys = (0.5 - (np.arange(R) + 0.5) / R) * SIZE

    def gather(key, rows, cols_x, scale=1.0, off=0.0):
        d, nn, tile = L[key]; S = d.shape[0]; t = tile * scale
        ui = (((cols_x + off) / t) * S).astype(np.int64) % S
        vi = (((-ys[rows] + off) / t) * S).astype(np.int64) % S
        return d[vi[:, None], ui[None, :]].astype(np.float32), nn[vi[:, None], ui[None, :]].astype(np.float32)

    CH = 256
    for r0 in range(0, R, CH):
        rows = np.arange(r0, min(R, r0 + CH)); sl = slice(r0, r0 + len(rows))
        w_tr = trk[sl]
        w_wd = wadi[sl] * (1 - w_tr)
        rest = np.clip(1 - w_tr - w_wd, 0, 1)
        rk = rockm[sl]
        w_rk = rest * rk
        rem = rest * (1 - rk)
        w_pan = rem * pan[sl]
        rem2 = rem * (1 - pan[sl])
        dn = dune[sl]
        flat = rem2 * (1 - dn)
        sc = scree[sl]
        w = {"track": w_tr, "wadi": w_wd, "rock": w_rk * (1 - rvar[sl]), "rock2": w_rk * rvar[sl], "pan": w_pan,
             "dune": rem2 * dn, "sand": flat * (1 - gvar[sl]) * (1 - 0.6 * sc), "gravel": flat * (gvar[sl] + (1 - gvar[sl]) * 0.6 * sc)}
        acc_d = np.zeros((len(rows), R, 3), np.float32); acc_n = np.zeros_like(acc_d); tot = np.zeros((len(rows), R, 1), np.float32)
        for key, wk in w.items():
            d1, n1 = gather(key, rows, xs)
            d2, n2 = gather(key, rows, xs, 2.37, 17.3)
            wk = wk[..., None]
            acc_d += wk * (0.62 * d1 + 0.38 * d2); acc_n += wk * (0.62 * n1 + 0.38 * n2); tot += wk
        acc_d /= np.maximum(tot, 1e-4); acc_n /= np.maximum(tot, 1e-4)
        shade = (macro[sl] * ao[sl] * (1 + 0.08 * crest[sl]))[..., None]
        acc_d *= shade
        out_d[sl] = np.clip(acc_d, 0, 255).astype(np.uint8)
        nv = acc_n / 127.5 - 1; nv /= np.linalg.norm(nv, axis=-1, keepdims=True) + 1e-6
        out_n[sl] = ((nv + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return out_d, out_n


def write_terrain(T, shade_pts):
    os.makedirs(os.path.join(TER, "meshes", "tex"), exist_ok=True); os.makedirs(os.path.join(TER, "textures"), exist_ok=True)
    Image.fromarray((T.h * 255).round().astype(np.uint8)).save(os.path.join(TER, "textures", "heightmap.png"))
    np.save(os.path.join(TER, "textures", "heightmap.npy"), T.h.astype(np.float32))
    t0 = time.time()
    d, nrm = bake_terrain(T, shade_pts)
    Image.fromarray(d).save(os.path.join(TER, "meshes", "tex", "terrain_diff.jpg"), quality=90)
    Image.fromarray(nrm).save(os.path.join(TER, "meshes", "tex", "terrain_nor.jpg"), quality=92)
    Image.fromarray(d).resize((1024, 1024), Image.LANCZOS).save(os.path.join(TER, "meshes", "tex", "terrain_preview.jpg"), quality=88)
    print(f"  terrain bake {time.time() - t0:.0f}s", flush=True)
    n = N; dx = SIZE / (n - 1)
    Hm = T.h * HEIGHT
    P = np.stack([T.X.ravel(), T.Y.ravel(), Hm.ravel()], 1)
    gx = np.gradient(Hm, axis=1) / dx; gy = -np.gradient(Hm, axis=0) / dx
    Nn = np.stack([-gx, -gy, np.ones_like(gx)], -1).reshape(-1, 3); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    UV = np.stack([(jj / (n - 1)).ravel(), (1 - ii / (n - 1)).ravel()], 1)
    a = (ii[:-1, :-1] * n + jj[:-1, :-1]).ravel()
    tris = np.concatenate([np.stack([a, a + n, a + 1], 1), np.stack([a + 1, a + n, a + n + 1], 1)])
    m = Mesh(); m.material("terrain")
    m.add_arrays("terrain", P, UV, Nn, tris)
    m.write_glb(os.path.join(TER, "meshes", "terrain.glb"),
                {"terrain": dict(tex="uri:tex/terrain_diff.jpg", normal="uri:tex/terrain_nor.jpg", rough=0.98)})
    GA.write_model(TER, "desert_terrain", f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="desert_terrain">
    <static>true</static>
    <link name="link">
      <collision name="collision"><geometry><heightmap>
        <uri>model://desert_terrain/textures/heightmap.png</uri><size>{SIZE} {SIZE} {HEIGHT}</size><pos>0 0 0</pos>
      </heightmap></geometry></collision>
      <visual name="visual"><geometry><mesh><uri>model://desert_terrain/meshes/terrain.glb</uri></mesh></geometry></visual>
    </link>
  </model>
</sdf>""")


# ----------------------------------------------------------------------------- horizon
def write_far(T):
    os.makedirs(os.path.join(FAR_M, "tex"), exist_ok=True)
    d = np.asarray(Image.open(_img("aerial_sand", "diff")).convert("RGB").resize((1024, 1024), Image.LANCZOS), np.float32)
    lum = d.mean(-1, keepdims=True); tint = np.array((1.0, 0.84, 0.62), np.float32); tint /= tint.mean()
    d = 0.6 * d + 0.4 * lum * tint
    Image.fromarray(np.clip(d * 1.05, 0, 255).astype(np.uint8)).save(os.path.join(FAR_M, "tex", "far_sand.jpg"), quality=88)
    st, E = 8.0, 700.0
    xs = np.arange(-E, E + 0.1, st); k = len(xs)
    P, UV = [], []
    for y in xs[::-1]:
        for x in xs:
            inside = max(abs(x), abs(y)) < HALF
            z = skirt_z(T, x, y) - (0.6 if inside else (0.15 if max(abs(x), abs(y)) == HALF else 0))
            P.append((x, y, z)); UV.append((x / 40.0, y / 40.0))
    P = np.array(P); tris = []
    for i in range(k - 1):
        for j in range(k - 1):
            cx, cy = (xs[j] + xs[j + 1]) / 2, (xs[::-1][i] + xs[::-1][i + 1]) / 2
            if max(abs(cx), abs(cy)) < HALF - st:
                continue
            a = i * k + j
            tris += [(a, a + k, a + 1), (a + 1, a + k, a + k + 1)]
    tris = np.array(tris)
    # smooth normals from the grid
    Z = P[:, 2].reshape(k, k)
    gx = np.gradient(Z, axis=1) / st; gy = -np.gradient(Z, axis=0) / st
    Nn = np.stack([-gx, -gy, np.ones_like(gx)], -1).reshape(-1, 3); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    m = Mesh(); m.material("far_sand")
    m.add_arrays("far_sand", P, UV, Nn, tris)
    m.write_glb(os.path.join(FAR_M, "far.glb"), {"far_sand": dict(tex="uri:tex/far_sand.jpg", rough=1.0)})
    GA.write_model(os.path.join(MODELS, "desert_far"), "desert_far", """<?xml version="1.0"?>
<sdf version="1.9"><model name="desert_far"><static>true</static><link name="link">
  <visual name="v"><cast_shadows>false</cast_shadows><geometry><mesh><uri>model://desert_far/meshes/far.glb</uri></mesh></geometry></visual>
</link></model></sdf>""")
    print("  horizon: distant dunes and mesas", flush=True)


# ----------------------------------------------------------------------------- targets
TARGET_TYPES = [
    ("person_desert_stand", 1.2, True), ("person_desert_crouch", 1.2, True), ("person_ghillie_desert", 1.4, True),
    ("person_plain_stand", 1.2, False), ("person_plain_prone", 1.2, False),
    ("tent_desert", 2.6, True), ("jeep_desert_net", 3.2, True), ("camel", 1.8, False), ("gazelle", 1.0, False),
]


def build_targets():
    tex = lambda f: os.path.join(VEG_T, f)
    grass = dict(tex=tex("dry_grass.png"), alpha=True, double=True, cutoff=0.4, rough=0.95)
    net = dict(tex=tex("net_desert.png"), alpha=True, double=True, cutoff=0.45, rough=0.9)
    skin = dict(color=(0.55, 0.4, 0.3), rough=0.7); dark = dict(color=(0.08, 0.08, 0.08), rough=0.6)
    specs = {
        "person_desert_stand": (GA.humanoid("stand", ""), {"cloth": dict(tex=tex("camo_desert_a.png")), "skin": skin, "dark": dark}, 1),
        "person_desert_crouch": (GA.humanoid("crouch", ""), {"cloth": dict(tex=tex("camo_desert_c.png")), "skin": skin, "dark": dark}, 1),
        "person_ghillie_desert": (DA.desert_ghillie(GA.humanoid), {"cloth": dict(tex=tex("camo_desert_b.png")), "skin": skin, "dark": dark, "g_grass": grass, "g_leaf": net}, 1),
        "person_plain_stand": (GA.humanoid("stand", ""), {"cloth": dict(tex=tex("plain_red.png")), "skin": skin, "dark": dark}, 1),
        "person_plain_prone": (GA.humanoid("prone", ""), {"cloth": dict(tex=tex("plain_blue.png")), "skin": skin, "dark": dark}, 1),
        "tent_desert": (GA.tent(""), {"cloth": dict(tex=tex("camo_desert_a.png"), double=True)}, 2),
        "jeep_desert_net": (FA.camo_net_jeep(GA.jeep, ""), {"body": dict(tex=tex("camo_desert_b.png"), rough=0.6), "dark": dark,
                                                           "glass": dict(color=(0.1, 0.13, 0.15), rough=0.1), "g_leaf": net}, 2),
        "camel": (DA.camel(), {"hide": dict(color=(0.52, 0.39, 0.26), rough=0.95), "belly": dict(color=(0.6, 0.48, 0.34)), "dark": dark}, 3),
        "gazelle": (DA.gazelle(), {"hide": dict(color=(0.6, 0.44, 0.28), rough=0.9), "belly": dict(color=(0.82, 0.78, 0.72)), "dark": dark}, 3),
    }
    for name, (mesh, mats, label) in specs.items():
        md = os.path.join(MODELS, name)
        mesh.write_glb(os.path.join(md, "meshes", name + ".glb"), mats)
        GA.write_model(md, name, GA.static_mesh_model(name, name + ".glb", None, label))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--targets", type=int, default=9)
    ap.add_argument("--force-textures", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    build_textures(args.force_textures)
    T = DesertTerrain()
    MATS = plant_mats()
    print(f"  terrain {time.time() - t0:.0f}s", flush=True)

    # ---------------- Poly Haven desert scans, simplified for real time (cached after the first run)
    PH = {}
    for nm, tris in (("quiver_tree_01", 20000), ("quiver_tree_02", 12000), ("searsia_burchellii", 7000), ("searsia_lucida", 4500),
                     ("wild_rooibos_bush", 1600), ("othonna_cerarioides", 2500), ("didelta_spinosa", 5000),
                     ("cheiridopsis_succulent", 700), ("dead_quiver_trunk", 2500), ("dead_quiver_branch_01", 1200),
                     ("namaqualand_boulder_02", 2600), ("namaqualand_boulder_03", 2600), ("namaqualand_boulder_04", 2600),
                     ("namaqualand_boulder_05", 1800), ("namaqualand_boulders_01", 1500), ("namaqualand_rocks_01", 600),
                     ("namaqualand_stones_01", 400)):
        pieces, mats = DA.load_ph(nm, VEG_T, tris)
        PH[nm] = pieces; MATS.update(mats)
    MATS["bark_acacia"] = dict(tex=MATS["ph_dead_quiver_trunk_0"]["tex"], rough=0.95, color=(0.42, 0.36, 0.31))
    print(f"  {sum(len(v) for v in PH.values())} scanned plant/rock variants loaded {time.time() - t0:.0f}s", flush=True)

    tiles = {}

    def tile(x, y, layer):
        i = int(np.clip((x + HALF) // TILE, 0, NT - 1)); j = int(np.clip((y + HALF) // TILE, 0, NT - 1))
        k = (i, j, layer)
        if k not in tiles:
            tiles[k] = Mesh()
        return tiles[k]

    big = []          # (x, y, radius): trees, large shrubs, boulders (targets keep clear of these)
    shade = []        # (x, y, radius, strength): contact shadows baked into the ground texture
    near_base = lambda x, y, r: math.hypot(x - BASE_XY[0], y - BASE_XY[1]) < r
    f_track = lambda x, y: T.sample(T.track_d, x, y)
    f_wadi = lambda x, y: T.sample(T.wadi_d, x, y)

    def put(nm, layer, size, x, y, sink=0.05, by="h"):
        p = PH[nm][int(rng.integers(0, len(PH[nm])))]
        ext = p.extent
        s = size / max(ext[2] if by == "h" else max(ext[0], ext[1]), 1e-3)
        tile(x, y, layer).merge(p, (x, y, T.z(x, y) - sink * size), rng.uniform(0, 2 * math.pi), s)
        return s * max(ext[0], ext[1]) / 2

    def scatter(count, pred, fn, tries=60000, lim=HALF - 3):
        c = 0
        for _ in range(tries):
            if c >= count:
                break
            x, y = rng.uniform(-lim, lim, 2)
            if pred(x, y):
                fn(x, y); c += 1
        return c

    # ---------------- large vegetation and rocks (placed before targets)
    def acacia_at(x, y):
        m, info = DA.acacia(int(rng.integers(0, 10 ** 6)))
        tile(x, y, "plants").merge(m, (x, y, T.z(x, y) - 0.2), rng.uniform(0, 2 * math.pi), 1.0)
        big.append((x, y, 1.5)); shade.append((x, y, info["R"] * 0.9, 0.42))
    n_ac = scatter(22, lambda x, y: (5 < f_wadi(x, y) < 22 or rng.random() < 0.08) and T.sample(T.dune, x, y) < 0.15
                   and T.slope(x, y) < 0.2 and not near_base(x, y, 20) and f_track(x, y) > 5, acacia_at)

    def quiver_at(x, y):
        nm = "quiver_tree_01" if rng.random() < 0.6 else "quiver_tree_02"
        r = put(nm, "plants", rng.uniform(3.2, 5.5), x, y)
        big.append((x, y, max(r, 1.2))); shade.append((x, y, 2.0, 0.3))
    n_q = scatter(16, lambda x, y: (T.sample(T.scree, x, y) > 0.3 or rng.random() < 0.05) and T.slope(x, y) < 0.45
                  and T.sample(T.dune, x, y) < 0.1 and not near_base(x, y, 20), quiver_at)

    def big_shrub_at(x, y):
        nm = ["searsia_burchellii", "searsia_lucida", "didelta_spinosa"][int(rng.integers(0, 3))]
        r = put(nm, "plants", rng.uniform(1.6, 3.0), x, y)
        big.append((x, y, max(r, 1.0))); shade.append((x, y, max(r, 1.0) * 1.1, 0.35))
    n_bs = scatter(55, lambda x, y: (3 < f_wadi(x, y) < 18 or (rng.random() < 0.25 and T.sample(T.dune, x, y) < 0.1))
                   and T.slope(x, y) < 0.3 and not near_base(x, y, 16) and f_track(x, y) > 3, big_shrub_at)

    def boulder_at(x, y):
        nm = ["namaqualand_boulder_02", "namaqualand_boulder_03", "namaqualand_boulder_04", "namaqualand_boulder_05"][int(rng.integers(0, 4))]
        r = put(nm, "props", rng.uniform(0.8, 2.6), x, y, sink=0.12, by="w")
        big.append((x, y, r)); shade.append((x, y, r * 1.2, 0.3))
    n_bo = scatter(55, lambda x, y: (T.sample(T.scree, x, y) > 0.2 or T.sample(T.rock, x, y) > 0.3 or rng.random() < 0.04)
                   and not near_base(x, y, 16) and f_track(x, y) > 3, boulder_at)
    print(f"  large: {n_ac} acacias, {n_q} quiver trees, {n_bs} big shrubs, {n_bo} boulders {time.time() - t0:.0f}s", flush=True)

    # ---------------- targets (in the open or beside cover, never on plateaus or in the riverbed)
    big_xy = np.array([(b[0], b[1]) for b in big]); big_r = np.array([b[2] for b in big])
    targets, placed = [], []
    for i in range(args.targets):
        name, rad, camo = TARGET_TYPES[i % len(TARGET_TYPES)]
        for _ in range(4000):
            x, y = rng.uniform(-70, 70, 2)
            if f_track(x, y) < 3 or f_wadi(x, y) < 5 or T.slope(x, y) > 0.22 or T.sample(T.rock, x, y) > 0.2:
                continue
            if near_base(x, y, 25):
                continue
            if len(big_xy) and np.any(np.hypot(big_xy[:, 0] - x, big_xy[:, 1] - y) < big_r + rad + 1.0):
                continue
            if any(math.hypot(x - px, y - py) < 16 for px, py in placed):
                continue
            break
        else:
            continue
        placed.append((x, y))
        targets.append(dict(id=i, model=name, cls=name.split("_")[0], x=round(x, 2), y=round(y, 2), z=round(T.z(x, y) - 0.02, 2),
                            yaw=float(rng.uniform(0, 2 * math.pi)), camouflaged=camo, r=rad))
    print(f"  {len(targets)} targets placed", flush=True)

    def near_target(x, y, r):
        return any(math.hypot(x - t["x"], y - t["y"]) < r + t["r"] for t in targets)

    clear_of = lambda x, y, r=1.6: (not near_target(x, y, r)) and f_track(x, y) > 1.8 and not near_base(x, y, 6)

    # cover beside camouflaged targets (partly hidden)
    for t in targets:
        if t["camouflaged"] and rng.random() < 0.85:
            a = rng.uniform(0, 2 * math.pi); dd = t["r"] + rng.uniform(0.7, 1.5)
            bx, by = t["x"] + dd * math.cos(a), t["y"] + dd * math.sin(a)
            r = put("wild_rooibos_bush" if rng.random() < 0.6 else "othonna_cerarioides", "plants", rng.uniform(0.8, 1.3), bx, by)
            shade.append((bx, by, max(r, 0.6), 0.3))

    # ---------------- small plants, rocks and stones
    def small_shrub_at(x, y):
        nm = ["wild_rooibos_bush", "othonna_cerarioides", "wild_rooibos_bush", "didelta_spinosa"][int(rng.integers(0, 4))]
        r = put(nm, "plants", rng.uniform(0.6, 1.4), x, y)
        shade.append((x, y, max(r, 0.5), 0.28))
    n_ss = scatter(230, lambda x, y: (T.sample(T.dune, x, y) < 0.25 or rng.random() < 0.15) and T.sample(T.rock, x, y) < 0.5
                   and T.sample(T.pan, x, y) < 0.3 and clear_of(x, y), small_shrub_at)
    n_su = scatter(140, lambda x, y: T.sample(T.dune, x, y) < 0.1 and T.sample(T.pan, x, y) < 0.2 and clear_of(x, y, 1.0),
                   lambda x, y: put("cheiridopsis_succulent", "under", rng.uniform(0.2, 0.45), x, y, by="w"))
    n_dt = scatter(5, lambda x, y: T.sample(T.scree, x, y) > 0.2 and clear_of(x, y, 3),
                   lambda x, y: put("dead_quiver_trunk", "props", rng.uniform(1.6, 2.6), x, y))
    n_db = scatter(14, lambda x, y: T.sample(T.dune, x, y) < 0.2 and clear_of(x, y, 2),
                   lambda x, y: put("dead_quiver_branch_01", "props", rng.uniform(0.6, 1.2), x, y, by="w"))
    n_rk = scatter(60, lambda x, y: (T.sample(T.scree, x, y) > 0.1 or T.sample(T.pan, x, y) > 0.3 or rng.random() < 0.3)
                   and T.sample(T.dune, x, y) < 0.2 and clear_of(x, y, 2),
                   lambda x, y: put(["namaqualand_boulders_01", "namaqualand_rocks_01"][int(rng.integers(0, 2))], "props",
                                    rng.uniform(0.4, 1.1), x, y, sink=0.15, by="w"))
    n_st = scatter(90, lambda x, y: T.sample(T.dune, x, y) < 0.15 and clear_of(x, y, 1.2),
                   lambda x, y: put("namaqualand_stones_01", "under", rng.uniform(0.6, 1.4), x, y, sink=0.3, by="w"))
    # dry grass tufts: dense along the riverbed, sparse on plains, almost none on dunes and rock
    ng = 0
    for gx in np.arange(-HALF + 0.6, HALF - 0.6, 1.3):
        for gy in np.arange(-HALF + 0.6, HALF - 0.6, 1.3):
            x, y = gx + rng.uniform(-0.6, 0.6), gy + rng.uniform(-0.6, 0.6)
            wd = f_wadi(x, y)
            p = 0.55 * math.exp(-((wd - 7) / 7) ** 2) + 0.07
            p *= (1 - 0.92 * T.sample(T.dune, x, y)) * (1 - T.sample(T.rock, x, y)) * (1 - 0.9 * T.sample(T.pan, x, y))
            if wd < 3.5 or f_track(x, y) < 2.2 or near_target(x, y, 0.4) or near_base(x, y, 4) or rng.random() > p:
                continue
            s = rng.uniform(0.35, 0.75)
            z = T.z(x, y) - 0.04
            uv = DA.DRY_GRASS_UV[int(rng.integers(0, 3)) if rng.random() > 0.08 else 3]
            yaw = rng.uniform(0, math.pi)
            m = tile(x, y, "under")
            for dyaw in (0, math.pi / 2):
                m.card("dry_grass", (x, y, z), s * 1.3, s, yaw + dyaw, rng.normal(0, 0.1), uv, normal_up=0.6)
            ng += 1
    print(f"  small: {n_ss} shrubs, {n_su} succulents, {n_dt} dead trunks, {n_db} branches, {n_rk} rock clusters, "
          f"{n_st} stone patches, {ng} grass tufts {time.time() - t0:.0f}s", flush=True)

    # ---------------- write vegetation tiles
    os.makedirs(VEG_M, exist_ok=True)
    for fn in os.listdir(VEG_M):
        if fn.startswith("tile_"):
            os.remove(os.path.join(VEG_M, fn))
    tris = 0
    for k in list(tiles):
        i, j, layer = k
        m = tiles[k]
        m.write_glb(os.path.join(VEG_M, f"tile_{i}_{j}_{layer}.glb"), MATS)
        tris += sum(len(f) * (len(f[0]) - 2) for f in m.faces.values()) + sum(sum(len(t) for t in b[3].values()) for b in m.blocks)
        tiles[k] = None
    GA.write_model(os.path.join(MODELS, "desert_veg"), "desert_veg", """<?xml version="1.0"?>
<sdf version="1.9"><model name="desert_veg"><static>true</static><link name="link"/></model></sdf>""")
    print(f"  {len(tiles)} tile meshes, {tris / 1e6:.2f} M triangles {time.time() - t0:.0f}s", flush=True)

    write_terrain(T, shade)
    write_far(T)
    build_targets()

    # ---------------- world SDF
    tiles_sdf = ""
    for i in range(NT):
        for j in range(NT):
            vis = ""
            for layer, shadow in (("plants", "true"), ("under", "false"), ("props", "true")):
                if (i, j, layer) in tiles:
                    vis += f"""<visual name="{layer}"><cast_shadows>{shadow}</cast_shadows><geometry><mesh><uri>model://desert_veg/meshes/tile_{i}_{j}_{layer}.glb</uri></mesh></geometry></visual>"""
            if vis:
                tiles_sdf += f"""    <model name="veg_{i}_{j}"><static>true</static><link name="l">{vis}</link></model>\n"""
    tgt_sdf = "".join(f"""    <include><name>target_{t['id']}_{t['model']}</name><uri>model://{t['model']}</uri><pose>{t['x']:.2f} {t['y']:.2f} {t['z']:.2f} 0 0 {t['yaw']:.3f}</pose></include>\n""" for t in targets)
    bz = T.z(*BASE_XY)
    gui = open(os.path.join(WS, "scripts", "gui_block.xml")).read().replace("0.62 0.76 0.92", "0.74 0.81 0.90")
    sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="desert">
    <physics name="4ms" type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <gravity>0 0 -9.8</gravity>
    <scene>
      <ambient>0.56 0.53 0.50 1</ambient>
      <background>0.74 0.81 0.90 1</background>
      <shadows>true</shadows>
      <grid>false</grid>
      <sky><clouds><speed>3</speed><humidity>0.18</humidity><mean_size>0.4</mean_size></clouds></sky>
    </scene>
{gui}
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 300 0 0 0</pose>
      <diffuse>1.0 0.94 0.82 1</diffuse>
      <specular>0.25 0.24 0.22 1</specular>
      <intensity>1.25</intensity>
      <direction>-0.55 0.38 -0.74</direction>
    </light>

    <include><name>terrain</name><uri>model://desert_terrain</uri></include>
    <include><name>horizon</name><uri>model://desert_far</uri></include>
    <model name="helipad"><static>true</static><pose>{BASE_XY[0]} {BASE_XY[1]} {bz + 0.02:.2f} 0 0 0</pose><link name="l">
      <visual name="pad"><geometry><cylinder><radius>2.6</radius><length>0.12</length></cylinder></geometry><material><diffuse>0.33 0.31 0.28 1</diffuse><ambient>0.33 0.31 0.28 1</ambient></material></visual>
      <visual name="h1"><pose>0 -0.6 0.065 0 0 0</pose><geometry><box><size>1.8 0.25 0.01</size></box></geometry><material><diffuse>0.95 0.95 0.9 1</diffuse><ambient>0.95 0.95 0.9 1</ambient></material></visual>
      <visual name="h2"><pose>0 0.6 0.065 0 0 0</pose><geometry><box><size>1.8 0.25 0.01</size></box></geometry><material><diffuse>0.95 0.95 0.9 1</diffuse><ambient>0.95 0.95 0.9 1</ambient></material></visual>
      <visual name="h3"><pose>0 0 0.065 0 0 0</pose><geometry><box><size>0.25 1.2 0.01</size></box></geometry><material><diffuse>0.95 0.95 0.9 1</diffuse><ambient>0.95 0.95 0.9 1</ambient></material></visual>
    </link></model>
{tiles_sdf}{tgt_sdf}
    <include><name>camo_drone</name><uri>model://camo_drone</uri><pose>{BASE_XY[0]} {BASE_XY[1]} {bz + 0.6:.2f} 0 0 0.78</pose></include>
  </world>
</sdf>
"""
    with open(os.path.join(WS, "worlds", "desert.sdf"), "w") as f:
        f.write(sdf)
    for t in targets:
        t.pop("r", None)
    with open(os.path.join(WS, "worlds", "targets.json"), "w") as f:
        json.dump(dict(seed=args.seed, world="desert", terrain_size=SIZE, targets=targets), f, indent=2)
    with open(os.path.join(WS, "worlds", "world_info.json"), "w") as f:
        json.dump(dict(world="desert", sdf="desert.sdf", terrain_dir="desert_terrain", size=SIZE, height=HEIGHT,
                       base=list(BASE_XY)), f, indent=2)
    print(f"world written: {len(targets)} targets, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
