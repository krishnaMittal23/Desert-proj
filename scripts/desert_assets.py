#!/usr/bin/env python3
"""Desert asset builders: dry-grass atlas, umbrella acacia, camel, gazelle, desert camouflage patterns.
Shared helpers (cards, foliage normals, Poly Haven import, ghillie, camo net) come from forest_assets."""
import os, math, json, shutil, pickle
import numpy as np
from PIL import Image, ImageDraw
from meshlib import Mesh
from forest_assets import cell_uv, foliage_normals, _unit, _quat_mat, _CT, _NC, SRC
from forest_textures import bleed, _jit

PI = math.pi
CACHE = os.path.join(SRC, "cache")


# ----------------------------------------------------------------------------- Poly Haven import (multi-material, decimated)
def _decimate(P, N, UV, I, target, alpha=False, seed=0):
    """Reduce a triangle mesh to about `target` triangles; UVs/normals are copied from the nearest original vertex.
    Scans store unwelded vertices (every edge looks like a border), so identical positions are welded first.
    Leaf (alpha) geometry made of thousands of separate cards cannot collapse much, so if it is still over
    budget a random subset of leaf triangles is kept (slightly sparser foliage, invisible from 28 m)."""
    import pyfqmr
    from scipy.spatial import cKDTree
    q = np.round(P / 1e-4).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    Pw, Iw = P[first], inv.reshape(-1)[I]
    Iw = Iw[(Iw[:, 0] != Iw[:, 1]) & (Iw[:, 1] != Iw[:, 2]) & (Iw[:, 0] != Iw[:, 2])]
    s = pyfqmr.Simplify()
    s.setMesh(Pw.astype(np.float64), Iw.astype(np.int32))
    s.simplify_mesh(target_count=int(target), aggressiveness=7, preserve_border=not alpha, verbose=False)
    V2, F2, _ = s.getMesh()
    F2 = F2.astype(np.int64)
    if alpha and len(F2) > 1.3 * target:
        keep = np.random.default_rng(seed).choice(len(F2), int(target), replace=False)
        F2 = F2[np.sort(keep)]
    if not alpha and len(F2) > 1.5 * target:       # stubborn solid mesh: allow its borders to move too
        s.setMesh(V2, F2.astype(np.int32))
        s.simplify_mesh(target_count=int(target), aggressiveness=7, preserve_border=False, verbose=False)
        V2, F2, _ = s.getMesh(); F2 = F2.astype(np.int64)
    used = np.unique(F2)
    remap = np.full(len(V2), -1, np.int64); remap[used] = np.arange(len(used))
    V2, F2 = V2[used], remap[F2]
    _, nn = cKDTree(P).query(V2)
    return V2, N[nn], UV[nn], F2


def load_ph(name, tex_dir, max_tris=4000, combine=False):
    """Load a Poly Haven glTF -> (pieces, mats).
    One piece per mesh node (Poly Haven ships plant/rock variants as separate nodes), or one combined piece.
    Every primitive keeps its own material; BLEND/MASK leaves become alpha cut-outs. Each piece is centred,
    base at z=0, Z-up, and simplified to about max_tris triangles (cached in assets_src/cache)."""
    d = os.path.join(SRC, "models", name)
    g = json.load(open(os.path.join(d, name + ".gltf")))
    os.makedirs(tex_dir, exist_ok=True)
    alpha_src = os.path.join(d, "textures", f"{name}_alpha_1k.jpg")
    mats, mnames = {}, []
    for mi, mat in enumerate(g.get("materials", [{}])):
        mn = f"ph_{name}_{mi}"
        am = mat.get("alphaMode", "OPAQUE")
        cut = am in ("MASK", "BLEND") and os.path.exists(alpha_src)
        spec = dict(rough=0.9, double=bool(mat.get("doubleSided")) or cut)
        if cut:
            spec.update(alpha=True, cutoff=float(mat.get("alphaCutoff", 0.45)))
        for key, slot in (("baseColorTexture", "tex"), ("normalTexture", "normal")):
            t = mat.get("pbrMetallicRoughness", {}).get(key) if key == "baseColorTexture" else mat.get(key)
            if t is None:
                continue
            uri = g["images"][g["textures"][t["index"]]["source"]]["uri"]
            if slot == "tex" and cut:
                # JPG colour + separate alpha map -> one RGBA PNG (colour bled into transparent texels, no dark halos)
                fn = f"ph_{name}_{os.path.splitext(os.path.basename(uri))[0]}_rgba.png"
                if not os.path.exists(os.path.join(tex_dir, fn)):
                    rgb = Image.open(os.path.join(d, uri)).convert("RGB")
                    a = Image.open(alpha_src).convert("L").resize(rgb.size)
                    im = rgb.copy(); im.putalpha(a)
                    bleed(im).save(os.path.join(tex_dir, fn))
            else:
                fn = f"{mn}_{slot}{os.path.splitext(uri)[1]}"
                if not os.path.exists(os.path.join(tex_dir, fn)):
                    shutil.copy(os.path.join(d, uri), os.path.join(tex_dir, fn))
            spec[slot] = "uri:tex/" + fn
        mats[mn] = spec; mnames.append(mn)
    key = os.path.join(CACHE, f"{name}_{max_tris}_{int(combine)}.pkl")
    if os.path.exists(key):
        groups = pickle.load(open(key, "rb"))
    else:
        buf = open(os.path.join(d, g["buffers"][0]["uri"]), "rb").read()

        def acc(i):
            a = g["accessors"][i]; bv = g["bufferViews"][a["bufferView"]]
            off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            dt = np.dtype(_CT[a["componentType"]]); nc = _NC[a["type"]]
            stride = bv.get("byteStride", 0) or dt.itemsize * nc
            raw = np.frombuffer(buf, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * nc, offset=off)
            out = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * nc), (stride, 1)).copy()
            return out.view(dt).reshape(a["count"], nc)

        groups = []
        for node in g["nodes"]:
            if "mesh" not in node:
                continue
            M = np.diag(node.get("scale", [1, 1, 1])).astype(float)
            if "rotation" in node:
                M = _quat_mat(node["rotation"]) @ M
            T = np.array(node.get("translation", [0, 0, 0]), float) if combine else np.zeros(3)
            prims = []
            for prim in g["meshes"][node["mesh"]]["primitives"]:
                P = acc(prim["attributes"]["POSITION"]).astype(float) @ M.T + T
                N = acc(prim["attributes"]["NORMAL"]).astype(float) @ M.T
                N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
                UV = acc(prim["attributes"]["TEXCOORD_0"]).astype(float)
                I = acc(prim["indices"]).reshape(-1, 3).astype(np.int64)
                P = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)               # Y-up -> Z-up
                N = np.stack([N[:, 0], -N[:, 2], N[:, 1]], 1)
                UV = np.stack([UV[:, 0], 1.0 - UV[:, 1]], 1)                # glTF -> OBJ convention
                prims.append([mnames[prim.get("material", 0)] if mnames else "ph", P, N, UV, I])
            groups.append(prims)
        if combine:
            groups = [sum(groups, [])]
        for prims in groups:
            total = sum(len(p[4]) for p in prims)
            if total > max_tris:
                for k, p in enumerate(prims):
                    tgt = max(40, int(max_tris * len(p[4]) / total))
                    if len(p[4]) > tgt:
                        p[1], p[2], p[3], p[4] = _decimate(p[1], p[2], p[3], p[4], tgt, alpha=bool(mats.get(p[0], {}).get("alpha")), seed=k)
            allP = np.concatenate([p[1] for p in prims])
            off = np.array([(allP[:, 0].min() + allP[:, 0].max()) / 2, (allP[:, 1].min() + allP[:, 1].max()) / 2, allP[:, 2].min()])
            for p in prims:
                p[1] = p[1] - off
        os.makedirs(CACHE, exist_ok=True)
        pickle.dump(groups, open(key, "wb"))
    pieces = []
    for prims in groups:
        pm = Mesh()
        for mn, P, N, UV, I in prims:
            pm.material(mn)
            pm.add_arrays(mn, P, UV, N, I)
        allP = np.concatenate([p[1] for p in prims])
        pm.extent = tuple(allP.max(0) - allP.min(0))
        pieces.append(pm)
    return pieces, mats

# desert camouflage palettes (gradient stops for forest_textures.camo_texture)
CAMO = {
    "camo_desert_a.png": ([(0.0, (198, 176, 132)), (0.35, (168, 140, 100)), (0.6, (128, 104, 74)), (0.85, (212, 194, 152)), (1.0, (150, 124, 88))], 51),
    "camo_desert_b.png": ([(0.0, (182, 156, 112)), (0.3, (146, 118, 82)), (0.55, (98, 80, 58)), (0.8, (204, 184, 140)), (1.0, (164, 138, 98))], 52),
    "camo_desert_c.png": ([(0.0, (190, 168, 122)), (0.4, (156, 140, 100)), (0.7, (122, 112, 82)), (1.0, (174, 146, 104))], 53),
}

# leaf palettes for the acacia and for the camouflage netting atlas
ACACIA_PAL = [(92, 104, 58), (110, 120, 66), (80, 92, 52), (124, 128, 74), (100, 108, 60)]
NET_PAL = [(176, 152, 108), (150, 126, 88), (196, 176, 132), (132, 112, 80), (168, 146, 102)]


def dry_grass_atlas(path, seed=7):
    """1024x256 atlas, 4 cells: three dry desert grass tufts + one dead twiggy clump."""
    rng = np.random.default_rng(seed)
    K = 512
    im = Image.new("RGBA", (4 * K, K), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    for cell in range(4):
        ox = cell * K
        if cell < 3:
            for _ in range(110):
                bx = ox + K * rng.normal(0.5, 0.11)
                h = K * rng.uniform(0.3, 0.95)
                lean = rng.normal(0, 0.4) * h
                w = rng.uniform(2.5, 5.5)
                c0 = _jit((128, 106, 70), rng, 14)
                c1 = _jit((214, 192, 142), rng, 16)
                segs = 6
                for s in range(segs):
                    t0, t1 = s / segs, (s + 1) / segs
                    P = lambda t, side: (bx + lean * t * t + side * w * (1 - t), K - 2 - h * t)
                    col = tuple(int(c0[i] + (c1[i] - c0[i]) * t1) for i in range(3)) + (255,)
                    dr.polygon([P(t0, -1), P(t0, 1), P(t1, 1), P(t1, -1)], fill=col)
        else:   # dead thorny twigs
            def twig(x, y, ang, L, wdt, depth):
                x2, y2 = x + math.cos(ang) * L, y - math.sin(ang) * L
                g = int(rng.uniform(90, 130))
                dr.line([(x, y), (x2, y2)], fill=(g + 20, g, g - 20, 255), width=max(1, int(wdt)))
                if depth > 0:
                    for _ in range(2 + int(rng.integers(0, 2))):
                        twig(x2, y2, ang + rng.normal(0, 0.55), L * rng.uniform(0.5, 0.75), wdt * 0.7, depth - 1)
            for _ in range(7):
                twig(ox + K * rng.uniform(0.35, 0.65), K - 2, PI / 2 + rng.normal(0, 0.45), K * rng.uniform(0.22, 0.34), 9, 4)
    im = im.resize((1024, 256), Image.LANCZOS)
    bleed(im).save(path)


DRY_GRASS_UV = [(i / 4 + 0.004, 0.01, (i + 1) / 4 - 0.004, 0.99) for i in range(4)]


def acacia(seed):
    """Umbrella thorn acacia: forked trunk, flat wide crown of leaf cards. Materials: bark_acacia, leaf_acacia(_in)."""
    rng = np.random.default_rng(seed)
    m = Mesh()
    H = rng.uniform(4.2, 6.2)
    R = rng.uniform(3.2, 4.8)
    lean = rng.normal(0, 0.35, 2)
    fork = np.array([lean[0] * 0.4, lean[1] * 0.4, H * rng.uniform(0.35, 0.5)])
    m.cylinder("bark_acacia", (0, 0, -0.3), fork, 0.22, 0.17, seg=8)
    tops = []
    for i in range(int(rng.integers(3, 5))):
        a = 2 * PI * i / 4 + rng.normal(0, 0.4)
        r = R * rng.uniform(0.35, 0.6)
        top = np.array([lean[0] + math.cos(a) * r, lean[1] + math.sin(a) * r, H * rng.uniform(0.85, 0.97)])
        mid = (fork + top) / 2 + np.array([0, 0, 0.3])
        m.cylinder("bark_acacia", fork, mid, 0.14, 0.1, seg=6)
        m.cylinder("bark_acacia", mid, top, 0.1, 0.05, seg=6)
        tops.append(top)
    c = np.array([lean[0], lean[1], H])
    rad = np.array([R, R * rng.uniform(0.8, 1.0), 0.7])
    start = len(m.v)
    for _ in range(int(230 * (R / 4) ** 2)):
        d = rng.normal(0, 1, 3); d[2] *= 0.3; d = _unit(d)
        p = c + d * rad * rng.uniform(0.15, 1.0)
        s = rng.uniform(1.5, 2.3)
        inner = np.linalg.norm((p - c) / rad) < 0.5
        m.card("leaf_acacia_in" if inner else "leaf_acacia", p, s, s, rng.uniform(0, 2 * PI), rng.uniform(0.95, 1.5),
               cell_uv(int(rng.integers(0, 4))))
    foliage_normals(m, start, c - np.array([0, 0, 0.6]), rad, upw=0.9)
    return m, dict(R=R, H=H)


def desert_ghillie(humanoid_fn, seed=3):
    """Prone sniper in a desert ghillie suit: body covered with dry-grass and burlap-net cards."""
    rng = np.random.default_rng(seed)
    m = humanoid_fn("prone", "")
    pts = np.asarray(m.v)
    for _ in range(80):
        p = pts[int(rng.integers(0, len(pts)))].copy()
        p[2] = max(0.0, p[2] - 0.05)
        s = rng.uniform(0.35, 0.6)
        yaw, pitch = rng.uniform(0, 2 * PI), rng.uniform(0.2, 1.0)
        if rng.random() < 0.65:
            m.card("g_grass", p, s, s * 0.8, yaw, pitch, DRY_GRASS_UV[int(rng.integers(0, 3))])
        else:
            m.card("g_leaf", p, s, s, yaw, pitch, cell_uv(int(rng.integers(0, 4))))
    return m


def camel():
    """Dromedary (about 2.1 m to the hump), facing +X. Materials: hide, belly, dark."""
    m = Mesh()
    m.material("hide", (0.52, 0.39, 0.26)); m.material("belly", (0.6, 0.48, 0.34)); m.material("dark", (0.16, 0.12, 0.09))
    m.ellipsoid("hide", (0, 0, 1.55), (0.85, 0.34, 0.36), seg=14, rings=9)          # body
    m.ellipsoid("hide", (-0.05, 0, 1.88), (0.42, 0.26, 0.32), seg=12, rings=8)       # hump
    m.ellipsoid("belly", (0, 0, 1.36), (0.7, 0.28, 0.16), seg=10, rings=6)
    m.cylinder("hide", (0.7, 0, 1.6), (1.05, 0, 1.25), 0.17, 0.12, seg=8)           # neck goes down...
    m.cylinder("hide", (1.05, 0, 1.25), (1.3, 0, 1.95), 0.12, 0.1, seg=8)            # ...then up
    m.ellipsoid("hide", (1.42, 0, 2.0), (0.24, 0.11, 0.12), seg=10, rings=7)          # head
    m.ellipsoid("dark", (1.64, 0, 1.97), (0.05, 0.06, 0.05), seg=6, rings=4)
    for s in (-1, 1):
        m.ellipsoid("hide", (1.32, s * 0.09, 2.1), (0.03, 0.03, 0.05), seg=6, rings=4)
    for x in (-0.55, 0.55):
        for y in (-0.16, 0.16):
            m.cylinder("hide", (x, y, 1.4), (x + 0.03, y, 0.75), 0.09, 0.06, seg=7)
            m.cylinder("hide", (x + 0.03, y, 0.75), (x, y, 0.06), 0.06, 0.05, seg=7)
            m.cylinder("dark", (x, y, 0.06), (x, y, 0.0), 0.09, 0.09, seg=7)
    m.cylinder("hide", (-0.8, 0, 1.6), (-0.9, 0, 1.1), 0.04, 0.02, seg=5)            # tail
    return m


def gazelle():
    """Small dorcas-type gazelle (about 1 m at the shoulder), facing +X. Materials: hide, belly, dark."""
    m = Mesh()
    m.material("hide", (0.7, 0.54, 0.36)); m.material("belly", (0.9, 0.86, 0.8)); m.material("dark", (0.12, 0.1, 0.08))
    m.ellipsoid("hide", (0, 0, 0.78), (0.45, 0.17, 0.19), seg=12, rings=8)
    m.ellipsoid("belly", (0, 0, 0.68), (0.38, 0.15, 0.1), seg=10, rings=6)
    m.cylinder("hide", (0.36, 0, 0.86), (0.52, 0, 1.18), 0.07, 0.05, seg=7)
    m.ellipsoid("hide", (0.6, 0, 1.2), (0.14, 0.06, 0.07), seg=9, rings=6)
    for s in (-1, 1):
        m.cylinder("dark", (0.55, s * 0.03, 1.26), (0.48, s * 0.06, 1.5), 0.015, 0.008, seg=5)   # horns
        m.ellipsoid("hide", (0.54, s * 0.07, 1.3), (0.02, 0.02, 0.06), seg=5, rings=4)          # ears
        m.cylinder("dark", (0.0, s * 0.18, 0.8), (0.3, s * 0.18, 0.8), 0.015, 0.015, seg=4, cap=False)  # flank stripe
    for x in (-0.3, 0.3):
        for y in (-0.08, 0.08):
            m.cylinder("hide", (x, y, 0.72), (x + 0.02, y, 0.0), 0.035, 0.02, seg=6)
    m.ellipsoid("belly", (-0.45, 0, 0.82), (0.05, 0.05, 0.07), seg=6, rings=4)
    return m
