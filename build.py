"""Real satellite pictures and heights for each route. Sentinel-2 (Earth Search, public), Copernicus GLO-30, ESA WorldCover.
photos/<id>-wide.webp   the whole area, 3072 x 3072, brightness = sqrt(reflectance / top)
photos/<id>-t<i>_<j>.webp   sharp tiles (1008 px and 8 px round the edge) along the route
photos/<id>-class-*.png  ground cover for the same frames; photos/<id>.i16.gz  heights 1536 x 1536; photos/<id>-meta.json; photos/<id>-days.jpg"""
import gzip, json, math, os, time, sys, numpy as np, rasterio, cv2, requests
from concurrent.futures import ThreadPoolExecutor
from rasterio.vrt import WarpedVRT
from rasterio.transform import from_bounds as tfb
from rasterio.enums import Resampling
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", GDAL_CACHEMAX="1500", VSI_CACHE="TRUE")
Wk = json.load(open("routes.json")); os.makedirs("photos", exist_ok=True)
# how each route's photos are picked: most cloud allowed (%), months, brightest value, how days are combined, how many days, sharp squares' metres a dot (0: none)
# in routes.json, as "look" on each route. wide: it needs two satellite passes side by side
C = {k: v["look"] for k, v in Wk.items()}
def search(bb, cl):
    it, body = [], dict(collections=["sentinel-2-l2a"], bbox=bb, limit=60, query={"eo:cloud_cover": {"lt": cl}})
    while len(it) < 2500:
        for t in range(8):
            try: r = requests.post("https://earth-search.aws.element84.com/v1/search", json=body, timeout=120); r.raise_for_status(); r = r.json(); break
            except Exception as ex: print("retry", ex); time.sleep(6 * (t + 1))
        else: break
        it += r["features"]; nx = [l for l in r.get("links", []) if l["rel"] == "next"]
        if not nx: break
        body = nx[0]["body"]
    return it
def read(fs, box, W, H, how=Resampling.average):
    T = tfb(*box, W, H); o = np.zeros((3, H, W), "u2"); c = np.zeros((H, W), "u1"); w, s, e, n = box
    for f in fs:
        b = f["bbox"]
        if b[0] > e or b[2] < w or b[1] > n or b[3] < s: continue
        for t in range(3):
            try:
                with rasterio.open(f["assets"]["scl"]["href"]) as d, WarpedVRT(d, crs="EPSG:4326", transform=T, width=W, height=H, resampling=Resampling.nearest) as v: cc = v.read(1)
                q = (c == 0) & (cc > 0)
                if q.any():
                    for i, k in enumerate(("red", "green", "blue")):
                        with rasterio.open(f["assets"][k]["href"]) as d, WarpedVRT(d, crs="EPSG:4326", transform=T, width=W, height=H, resampling=how) as v: a = v.read(1)
                        o[i][q] = a[q]
                    c[q] = cc[q]
                break
            except Exception as ex: print("read", f["id"], ex); time.sleep(3)
    c[(o == 0).all(0)] = 0; return o, c
bad = lambda c: (c == 0) | np.isin(c, (1, 3, 8, 9, 10))
def grow(m, k): return cv2.dilate(m.astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
def blend(st, how, k):
    if how == "first":  # the clearest day, holes filled from the next ones
        o = st[0][0].astype("f4"); left = grow(bad(st[0][1]), k) if bad(st[0][1]).mean() > .01 else st[0][1] == 0
        for a, c in st[1:]:
            q = left & ~grow(bad(c), k); w = cv2.GaussianBlur(q.astype("f4"), (0, 0), 3) * (c > 0); o = o * (1 - w) + a * w; left &= ~q
        return o
    A = np.stack([a for a, _ in st]).astype("f4"); M = np.stack([grow(bad(c), k) for _, c in st]); none = M.all(0)
    M[:, none] = np.stack([c == 0 for _, c in st])[:, none]  # never clear: use what there is
    A[np.repeat(M[:, None], 3, 1)] = np.nan; import warnings; warnings.simplefilter("ignore")
    o = np.nanpercentile(A, 25 if how == "low" else 50, axis=0); return np.nan_to_num(o)
def save(n, o, top): cv2.imwrite(f"photos/{n}.webp", (np.clip(o / top, 0, 1) ** .5 * 255).round().astype("u1")[::-1].transpose(1, 2, 0), [cv2.IMWRITE_WEBP_QUALITY, 95])
nm = lambda la, lo, s="": f"{'N' if la >= 0 else 'S'}{abs(la):02d}{s}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
def mosaic(urls, box, W, H, how, dt):
    o = np.zeros((H, W), dt); T = tfb(*box, W, H)
    for u in urls:
        try:
            with rasterio.open(u) as d, WarpedVRT(d, crs="EPSG:4326", transform=T, width=W, height=H, resampling=how, nodata=-32767 if dt == "f4" else 0) as v: a = v.read(1).astype(dt); q = a > -30000 if dt == "f4" else a > 0; o[q] = a[q]
        except Exception as ex: print("none", u.split("/")[-1], str(ex)[:80])
    return o
for n, k in Wk.items():
    if len(sys.argv) > 1 and n not in sys.argv[1:]: continue
    if os.path.exists(f"photos/{n}-meta.json"): continue
    c = C[n]; dy, dx = k["R"] / 110.95, k["R"] / (111.32 * math.cos(math.radians(k["lat"]))); box = (k["lon"] - dx, k["lat"] - dy, k["lon"] + dx, k["lat"] + dy); w, s, e, t = box
    rl = k["route"]; near = [min(p[1] for p in rl), min(p[0] for p in rl), max(p[1] for p in rl), max(p[0] for p in rl)] if rl else list(box)
    days = {}; it = search(list(box), c["cloud"])
    for f in it:
        if not c["months"] or f["properties"]["datetime"][5:7] in c["months"].split(): days.setdefault(f["properties"]["datetime"][:10], []).append(f)
    rank = sorted(days, key=lambda d: (-round(len({f["properties"].get("grid:code", f["id"]) for f in days[d]}) / 2) if C[n].get("wide") else 0, np.mean([f["properties"]["eo:cloud_cover"] for f in days[d]])))[:60]
    def small(d): o, q = read(days[d], box, 220, 220, Resampling.nearest); return d, o, float((~bad(q)).mean()), float((q > 0).mean())
    with ThreadPoolExecutor(14) as ex: res = [r for r in ex.map(small, rank)]
    res.sort(key=lambda r: -r[2]); print(n, "scenes", len(it), "days", len(days), [(d, round(a, 2), round(b, 2)) for d, _, a, b in res[:24]])
    im = [cv2.putText(np.ascontiguousarray((np.clip(o.astype("f4") / c["top"], 0, 1) ** .5 * 255).astype("u1")[::-1].transpose(1, 2, 0)), f"{d} {a:.2f}", (4, 14), 0, .45, (0, 0, 255), 1) for d, o, a, _ in res[:24]]
    while len(im) % 8: im.append(np.zeros((220, 220, 3), "u1"))
    cv2.imwrite(f"photos/{n}-days.jpg", np.vstack([np.hstack(im[i:i + 8]) for i in range(0, len(im), 8)]), [1, 88])
    pick = [r[0] for r in res[:c["days"]]]; pick = [d for d in c.get("like", "").split() if d in days] + [d for d in pick if d not in c.get("like", "")]
    N = 3072
    def frame(name, bx, W, H, g):
        with ThreadPoolExecutor(8) as ex: st = list(ex.map(lambda d: read(days[d], bx, W, H, Resampling.average if g > 14 else Resampling.cubic), pick))
        o = blend(st, c["how"], 9); save(name, o, c["top"]); hole = float((o == 0).all(0).mean()); print(name, "holes", round(hole, 4))
        u = [f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{nm(la, lo)}_Map.tif" for la in range(math.floor(bx[1] / 3) * 3, math.ceil(bx[3]), 3) for lo in range(math.floor(bx[0] / 3) * 3, math.ceil(bx[2]), 3)]
        cv2.imwrite(f"photos/{name.replace(n, n + '-class', 1)}.png", mosaic(u, bx, W, H, Resampling.nearest, "u1"))
    frame(f"{n}-wide", box, N, N, 2000 * k["R"] / N); tiles = []
    if c["res"]:
        res_ = c["res"]
        while True:
            km = 1.008 * res_; G = math.ceil(2 * k["R"] / km); xy = [((p[1] - w) / (2 * dx) * 2 * k["R"], (t - p[0]) / (2 * dy) * 2 * k["R"]) for p in rl]; ok = None
            for near_ in (4, 3, 2.5, 2, 1.5, 1):
                T_ = sorted({(int(x // km), int(y // km)) for a, b in xy for x in (a - near_, a, a + near_) for y in (b - near_, b, b + near_)})
                if len(T_) <= c.get("cap", 16): ok = near_; break
            if ok: break
            res_ *= 1.1
        gx, gy = km / (2 * k["R"]) * 2 * dx, km / (2 * k["R"]) * 2 * dy; print(n, "tiles", len(T_), "at", round(res_, 1), "m, reach", ok, "km")
        for i, j in T_:
            p = 8 / 1008; frame(f"{n}-t{i}_{j}", (w + (i - p) * gx, t - (j + 1 + p) * gy, w + (i + 1 + p) * gx, t - (j - p) * gy), 1024, 1024, res_); tiles.append([i, j])
    z = mosaic([f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{nm(la, lo, '_00_')}_00_DEM/Copernicus_DSM_COG_10_{nm(la, lo, '_00_')}_00_DEM.tif" for la in range(math.floor(s), math.ceil(t)) for lo in range(math.floor(w), math.ceil(e))], box, 1536, 1536, Resampling.average, "f4")
    gzip.open(f"photos/{n}.i16.gz", "wb").write(np.round(z).astype("<i2").tobytes()); print(n, "heights", z.min(), z.max())
    json.dump(dict(box=box, R=k["R"], days=pick, tiles=tiles, km=km if tiles else 0, top=c["top"]), open(f"photos/{n}-meta.json", "w"))
