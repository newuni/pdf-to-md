import pymupdf
rects = [
 (115.6, 61.01, 277.39, 72.44), (61.57, 127.8, 243.51, 140.06),
 (81.37, 160.03, 105.73, 170.49), (81.37, 187.27, 503.05, 231.14),
 (81.37, 171.88, 250.23, 184.95), (81.37, 261.21, 105.73, 271.67),
 (81.37, 289.18, 497.59, 317.65), (81.37, 273.79, 140.96, 286.86),
 (81.37, 347.73, 105.73, 358.18), (81.37, 375.7, 502.62, 434.23),
 (276.1, 580.87, 319.45, 591.33), (81.37, 360.3, 250.23, 373.37),
 (261.7, 391.09, 305.79, 404.17), (81.37, 632.2, 160.08, 642.65),
 (81.37, 659.43, 497.77, 687.9), (81.37, 644.04, 162.62, 657.11),
 (24.0, 16.5, 384.0, 24.5), (24.0, 819.0, 570.99, 827.0),
]
prects = [pymupdf.Rect(*r) for r in rects]
for i in range(len(prects)):
    b = prects[i]
    x0 = min([bb.x0 for bb in prects if abs(bb.x0 - b.x0) <= 3])
    x1 = max([bb.x1 for bb in prects if abs(bb.x1 - b.x1) <= 3])
    b.x0 = x0
    b.x1 = x1
    prects[i] = b
prects.sort(key=lambda b: (b.x0, b.y0))
print([tuple(round(v,2) for v in r) for r in prects][:6])
new_rects = [prects[0]]
for r in prects[1:]:
    r0 = new_rects[-1]
    if abs(r.x0-r0.x0) <= 3 and abs(r.x1-r0.x1) <= 3 and abs(r0.y1-r.y0) <= 10:
        r0 |= r
        new_rects[-1] = r0
        continue
    new_rects.append(r)
print(len(new_rects), [tuple(round(v,2) for v in r) for r in new_rects])
