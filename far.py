"""The land beyond each route's photo, so turning or tilting the map never shows an edge. Same sources as build.py, 2.5 times as wide, less detail.
photos/<id>-far.webp 2560 x 2560, photos/<id>-class-far.png, photos/<id>-far.i16.gz heights 640 x 640, photos/<id>-far-meta.json, photos/<id>-far-days.jpg"""
src = open("build.py").read(); exec(src[:src.index("for n, k in Wk.items():")])
OUT, N, H = 2.5, 2560, 640
for n in sys.argv[1:]:
    k, c = Wk[n], C[n]; R = k["R"] * OUT; dy, dx = R / 110.95, R / (111.32 * math.cos(math.radians(k["lat"]))); box = (k["lon"] - dx, k["lat"] - dy, k["lon"] + dx, k["lat"] + dy); w, s, e, t = box
    days = {}; it = search(list(box), max(c["cloud"], 0))
    for f in it:
        if not c["months"] or f["properties"]["datetime"][5:7] in c["months"].split(): days.setdefault(f["properties"]["datetime"][:10], []).append(f)
    def tiles(d): return len({f["properties"].get("grid:code", f["id"]) for f in days[d]})
    most = max(map(tiles, days)); rank = sorted(days, key=lambda d: (-(tiles(d) >= most * .6), np.mean([f["properties"]["eo:cloud_cover"] for f in days[d]])))[:60]
    def small(d): o, q = read(days[d], box, 220, 220, Resampling.nearest); return d, o, float((~bad(q)).mean()), float((q > 0).mean())
    with ThreadPoolExecutor(14) as ex: res = list(ex.map(small, rank))
    res.sort(key=lambda r: -r[2]); print(n, "scenes", len(it), "days", len(days), [(d, round(a, 2), round(b, 2)) for d, _, a, b in res[:24]])
    im = [cv2.putText(np.ascontiguousarray((np.clip(o.astype("f4") / c["top"], 0, 1) ** .5 * 255).astype("u1")[::-1].transpose(1, 2, 0)), f"{d} {a:.2f}", (4, 14), 0, .45, (0, 0, 255), 1) for d, o, a, _ in res[:24]]
    while len(im) % 8: im.append(np.zeros((220, 220, 3), "u1"))
    cv2.imwrite(f"photos/{n}-far-days.jpg", np.vstack([np.hstack(im[i:i + 8]) for i in range(0, len(im), 8)]), [1, 88])
    pick = [r[0] for r in res[:c["days"] + 6]]; pick = [d for d in c.get("like", "").split() if d in days] + [d for d in pick if d not in c.get("like", "")]
    # a corner no picked day covers would be black: add the clearest days that do cover it
    ok = lambda o: (o > 0).any(0) if o.ndim == 3 else o > 0
    seen = {d: ok(o) for d, o, _, _ in res}; cov = np.any([seen[d] for d in pick], 0); tried = set(seen)
    for turn in range(8):
        if (~cov).mean() < .002: break
        ys, xs = np.where(~cov); hb = (w + (e - w) * xs.min() / 220, t - (t - s) * (ys.max() + 1) / 220, w + (e - w) * (xs.max() + 1) / 220, t - (t - s) * ys.min() / 220)
        hits = lambda f: f["bbox"][0] < hb[2] and f["bbox"][2] > hb[0] and f["bbox"][1] < hb[3] and f["bbox"][3] > hb[1]
        more = sorted((d for d in days if d not in tried and any(map(hits, days[d]))), key=lambda d: (-sum(map(hits, days[d])), np.mean([f["properties"]["eo:cloud_cover"] for f in days[d] if hits(f)])))[:16]; tried |= set(more)
        with ThreadPoolExecutor(14) as ex:
            for d, o, _, _ in ex.map(small, more): seen[d] = ok(o)
        best = sorted((d for d in seen if d not in pick), key=lambda d: -(seen[d] & ~cov).mean())[:2]; gain = [d for d in best if (seen[d] & ~cov).mean() > .0005]
        print("gap", round(float((~cov).mean()), 4), "adding", gain); pick += gain; cov = np.any([seen[d] for d in pick], 0)
    with ThreadPoolExecutor(6) as ex: st = list(ex.map(lambda d: read(days[d], box, N, N), pick))
    o = blend(st, c["how"], 9); save(f"{n}-far", o, c["top"]); print("holes", float((o == 0).all(0).mean()))
    u = [f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{nm(la, lo)}_Map.tif" for la in range(math.floor(s / 3) * 3, math.ceil(t), 3) for lo in range(math.floor(w / 3) * 3, math.ceil(e), 3)]
    cv2.imwrite(f"photos/{n}-class-far.png", mosaic(u, box, N, N, Resampling.nearest, "u1"))
    z = mosaic([f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{nm(la, lo, '_00_')}_00_DEM/Copernicus_DSM_COG_10_{nm(la, lo, '_00_')}_00_DEM.tif" for la in range(math.floor(s), math.ceil(t)) for lo in range(math.floor(w), math.ceil(e))], box, H, H, Resampling.average, "f4")
    gzip.open(f"photos/{n}-far.i16.gz", "wb").write(np.round(z).astype("<i2").tobytes()); json.dump(dict(box=box, R=R, out=OUT, days=pick), open(f"photos/{n}-far-meta.json", "w"))

