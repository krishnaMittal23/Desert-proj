#!/usr/bin/env python3
"""Download CC0 desert assets (Namaqualand collection etc.) from Poly Haven (https://polyhaven.com, CC0 licence) into assets_src/."""
import os, sys, json, urllib.request

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(WS, "assets_src")

TEXTURES = ["aerial_sand", "sandy_gravel_02", "gravelly_sand", "dry_ground_01", "mud_cracked_dry_riverbed_002",
            "rock_face", "rocky_terrain_03", "red_sand"]
MODELS = ["quiver_tree_01", "quiver_tree_02", "searsia_burchellii", "searsia_lucida", "wild_rooibos_bush",
          "othonna_cerarioides", "didelta_spinosa", "cheiridopsis_succulent", "dead_quiver_trunk",
          "dead_quiver_branch_01", "namaqualand_boulder_02", "namaqualand_boulder_03", "namaqualand_boulder_04",
          "namaqualand_boulder_05", "namaqualand_boulders_01", "namaqualand_rocks_01", "namaqualand_stones_01"]


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "camo-sim-asset-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
        f.write(r.read())
    os.replace(path + ".part", path)
    print("  got", os.path.relpath(path, OUT), flush=True)


def files(asset):
    req = urllib.request.Request(f"https://api.polyhaven.com/files/{asset}", headers={"User-Agent": "camo-sim-asset-fetch"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "2k"
    for t in TEXTURES:
        f = files(t)
        for key, name in (("Diffuse", "diff"), ("nor_gl", "nor"), ("Rough", "rough"), ("AO", "ao"), ("Displacement", "disp")):
            if key in f and res in f[key]:
                fmt = "jpg" if "jpg" in f[key][res] else "png"
                get(f[key][res][fmt]["url"], os.path.join(OUT, "textures", t, f"{name}.{fmt}"))
    for m in MODELS:
        f = files(m)
        g = f["gltf"]["1k"]["gltf"]
        d = os.path.join(OUT, "models", m)
        get(g["url"], os.path.join(d, m + ".gltf"))
        for rel, info in g["include"].items():
            get(info["url"], os.path.join(d, rel))
        # the glTF leaf textures are JPGs without transparency; the separate Alpha map restores the leaf cut-outs
        if isinstance(f.get("Alpha"), dict) and "jpg" in f["Alpha"].get("1k", {}):
            get(f["Alpha"]["1k"]["jpg"]["url"], os.path.join(d, "textures", f"{m}_alpha_1k.jpg"))


if __name__ == "__main__":
    main()
