import io
import json
import gzip
import math
from PIL import Image, ImageFilter

try:
    import imageio.v3 as iio
except Exception:
    iio = None

from effects import build_keyframes


def is_transitional_mix(rgb, core_palette):
    r, g, b = rgb
    n = len(core_palette)
    for i in range(n):
        r1, g1, b1 = core_palette[i]
        for j in range(i + 1, n):
            r2, g2, b2 = core_palette[j]
            vx, vy, vz = r2 - r1, g2 - g1, b2 - b1
            len2 = vx * vx + vy * vy + vz * vz
            if len2 < 1600:
                continue
            wx, wy, wz = r - r1, g - g1, b - b1
            t = (wx * vx + wy * vy + wz * vz) / float(len2)
            if 0.03 < t < 0.97:
                px, py, pz = r1 + t * vx, g1 + t * vy, b1 + t * vz
                if (r - px) ** 2 + (g - py) ** 2 + (b - pz) ** 2 < 2200:
                    return True
    return False


def extract_core_palette(core_counts, dist_sq_thresh=2000):
    clusters = []
    for rgb, cnt in sorted(core_counts.items(), key=lambda x: x[1], reverse=True):
        placed = False
        for cl in clusters:
            cr, cg, cb = cl["rgb"]
            if (rgb[0] - cr) ** 2 + (rgb[1] - cg) ** 2 + (rgb[2] - cb) ** 2 <= dist_sq_thresh:
                tot = cl["count"] + cnt
                cl["rgb"] = (
                    int(round((cr * cl["count"] + rgb[0] * cnt) / tot)),
                    int(round((cg * cl["count"] + rgb[1] * cnt) / tot)),
                    int(round((cb * cl["count"] + rgb[2] * cnt) / tot)),
                )
                cl["count"] = tot
                placed = True
                break
        if not placed:
            clusters.append({"rgb": rgb, "count": cnt})
    sorted_cl = sorted(clusters, key=lambda x: x["count"], reverse=True)
    core_pal = []
    for cl in sorted_cl:
        rgb = cl["rgb"]
        if len(core_pal) >= 2 and is_transitional_mix(rgb, core_pal):
            continue
        core_pal.append(rgb)
    return core_pal if core_pal else [sorted_cl[0]["rgb"]]


def clean_grid_majority(grid, gw, gh, passes=5):
    cur = [row[:] for row in grid]
    for _ in range(passes):
        nxt = [row[:] for row in cur]
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                c = cur[y][x]
                if c is None:
                    continue
                counts = {}
                same_8 = 0
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        nc = cur[y + dy][x + dx]
                        if nc is not None:
                            counts[nc] = counts.get(nc, 0) + 1
                            if nc == c:
                                same_8 += 1
                if same_8 <= 2 and counts:
                    best_c, best_w = max(counts.items(), key=lambda item: item[1])
                    if best_w >= 5:
                        nxt[y][x] = best_c
        cur = nxt
    return cur


def dilate_mask_4(mask, w, h):
    out = [row[:] for row in mask]
    for y in range(h):
        for x in range(w):
            if mask[y][x]:
                if y > 0:
                    out[y - 1][x] = 1
                if y + 1 < h:
                    out[y + 1][x] = 1
                if x > 0:
                    out[y][x - 1] = 1
                if x + 1 < w:
                    out[y][x + 1] = 1
    return out


def rdp_simplify(points, epsilon):
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    dx, dy = end[0] - start[0], end[1] - start[1]
    norm = math.hypot(dx, dy)
    max_dist, index = -1.0, -1
    for i in range(1, len(points) - 1):
        px, py = points[i]
        dist = math.hypot(px - start[0], py - start[1]) if norm == 0 else abs(dy * px - dx * py + end[0] * start[1] - end[1] * start[0]) / norm
        if dist > max_dist:
            max_dist, index = dist, i
    if max_dist > epsilon:
        return rdp_simplify(points[:index + 1], epsilon)[:-1] + rdp_simplify(points[index:], epsilon)
    return [start, end]


def simplify_closed_polygon(poly, epsilon):
    if len(poly) < 4:
        return poly
    p0 = poly[0]
    split_idx = max(range(1, len(poly)), key=lambda i: math.hypot(poly[i][0] - p0[0], poly[i][1] - p0[1]))
    if split_idx == 0:
        return poly
    p1 = rdp_simplify(poly[:split_idx + 1], epsilon)
    p2 = rdp_simplify(poly[split_idx:] + [p0], epsilon)
    res = p1[:-1] + p2[:-1]
    return res if len(res) >= 3 else poly


def smooth_diagonal_stairs(pts, iterations=8, alpha=0.48):
    res = list(pts)
    for _ in range(iterations):
        n = len(res)
        if n < 4:
            break
        nxt = []
        for i in range(n):
            p_prev = res[(i - 1) % n]
            p0 = res[i]
            p_next = res[(i + 1) % n]
            v1x, v1y = p0[0] - p_prev[0], p0[1] - p_prev[1]
            v2x, v2y = p_next[0] - p0[0], p_next[1] - p0[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            is_sharp = False
            if l1 > 0 and l2 > 0:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < 0.05:
                    is_sharp = True
            if is_sharp:
                nxt.append(p0)
            else:
                mx = 0.5 * (p_prev[0] + p_next[0])
                my = 0.5 * (p_prev[1] + p_next[1])
                nxt.append((p0[0] * (1.0 - alpha) + mx * alpha, p0[1] * (1.0 - alpha) + my * alpha))
        res = nxt
    return res


def extract_contours(mask, w, h, scale_x, scale_y, off_x, off_y, epsilon=0.85, smooth_iters=8, round_digits=1):
    segments = {}

    def add_seg(p1, p2):
        if p1 != p2:
            segments.setdefault(p1, []).append(p2)

    for y in range(h + 1):
        for x in range(w + 1):
            tl = 1 if (x > 0 and y > 0 and mask[y - 1][x - 1]) else 0
            tr = 1 if (x < w and y > 0 and mask[y - 1][x]) else 0
            br = 1 if (x < w and y < h and mask[y][x]) else 0
            bl = 1 if (x > 0 and y < h and mask[y][x - 1]) else 0
            idx = (tl << 3) | (tr << 2) | (br << 1) | bl
            if idx == 0 or idx == 15:
                continue
            top, right, bottom, left = (2 * x + 1, 2 * y), (2 * x + 2, 2 * y + 1), (2 * x + 1, 2 * y + 2), (2 * x, 2 * y + 1)
            if idx == 1:
                add_seg(left, bottom)
            elif idx == 2:
                add_seg(bottom, right)
            elif idx == 3:
                add_seg(left, right)
            elif idx == 4:
                add_seg(right, top)
            elif idx == 5:
                add_seg(left, top)
                add_seg(right, bottom)
            elif idx == 6:
                add_seg(bottom, top)
            elif idx == 7:
                add_seg(left, top)
            elif idx == 8:
                add_seg(top, left)
            elif idx == 9:
                add_seg(top, bottom)
            elif idx == 10:
                add_seg(top, right)
                add_seg(bottom, left)
            elif idx == 11:
                add_seg(top, right)
            elif idx == 12:
                add_seg(right, left)
            elif idx == 13:
                add_seg(right, bottom)
            elif idx == 14:
                add_seg(bottom, left)

    polygons = []
    while segments:
        start = next(iter(segments))
        chain = [start]
        curr = start
        while True:
            nxt_list = segments.get(curr)
            if not nxt_list:
                break
            nxt = nxt_list.pop()
            if not nxt_list:
                del segments[curr]
            if nxt == start:
                break
            chain.append(nxt)
            curr = nxt
            if len(chain) > 30000:
                break
        if len(chain) >= 6:
            pts = [((p[0] - 1) * 0.5, (p[1] - 1) * 0.5) for p in chain]
            if smooth_iters > 0:
                pts = smooth_diagonal_stairs(pts, iterations=smooth_iters, alpha=0.48)
            pts = simplify_closed_polygon(pts, epsilon)
            if len(pts) >= 3:
                if round_digits == 0:
                    scaled = [[int(round(off_x + px * scale_x)), int(round(off_y + py * scale_y))] for px, py in pts]
                else:
                    scaled = [[round(off_x + px * scale_x, round_digits), round(off_y + py * scale_y, round_digits)] for px, py in pts]
                polygons.append(scaled)
    return polygons


def vectorize_pil_image(im, grid_size=440, max_colors=16, epsilon=0.85, target_max=468.0, fixed_box=None, smooth_iters=8, passes=5, round_digits=1):
    im = im.convert("RGBA")
    w0, h0 = im.size
    if w0 == 0 or h0 == 0:
        return []

    if fixed_box is None:
        up_scale = max(1.0, 640.0 / max(w0, h0))
        if up_scale > 1.05:
            im = im.resize((int(w0 * up_scale), int(h0 * up_scale)), Image.Resampling.BICUBIC)
        r_ch, g_ch, b_ch, a_ch = im.split()
        a_ch = a_ch.filter(ImageFilter.GaussianBlur(radius=1.0))
        a_ch = a_ch.point(lambda p: 255 if p >= 145 else 0)
        im = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))
        bbox = im.getbbox()
        if bbox:
            im = im.crop(bbox)
    else:
        im = im.crop(fixed_box)

    orig_w, orig_h = im.size
    if orig_w == 0 or orig_h == 0:
        return []

    fit_scale = min(target_max / orig_w, target_max / orig_h)
    final_w, final_h = orig_w * fit_scale, orig_h * fit_scale
    off_x, off_y = (512.0 - final_w) / 2.0, (512.0 - final_h) / 2.0

    g_scale = min(grid_size / orig_w, grid_size / orig_h)
    gw, gh = max(24, int(round(orig_w * g_scale))), max(24, int(round(orig_h * g_scale)))

    small = im.resize((gw, gh), Image.Resampling.NEAREST)
    _, _, _, sa = small.split()
    rgb_clean = small.convert("RGB").filter(ImageFilter.MedianFilter(size=3))
    quantized = rgb_clean.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal_raw = quantized.getpalette()
    q_pixels = list(quantized.getdata())
    a_pixels = list(sa.getdata())

    core_counts = {}
    all_counts = {}
    for y in range(gh):
        for x in range(gw):
            idx_p = y * gw + x
            if a_pixels[idx_p] < 128:
                continue
            c_idx = q_pixels[idx_p]
            rgb = (pal_raw[c_idx * 3], pal_raw[c_idx * 3 + 1], pal_raw[c_idx * 3 + 2])
            all_counts[rgb] = all_counts.get(rgb, 0) + 1
            if 1 < x < gw - 2 and 1 < y < gh - 2:
                is_core = True
                for dy in (-2, -1, 0, 1, 2):
                    for dx in (-2, -1, 0, 1, 2):
                        p_idx = (y + dy) * gw + (x + dx)
                        if a_pixels[p_idx] < 128 or q_pixels[p_idx] != c_idx:
                            is_core = False
                            break
                    if not is_core:
                        break
                if is_core:
                    core_counts[rgb] = core_counts.get(rgb, 0) + 1

    base_counts = core_counts if core_counts else all_counts
    if not base_counts:
        return []
    palette = extract_core_palette(base_counts, dist_sq_thresh=2000)

    def nearest_pal_idx(r, g, b):
        best_i, best_d = 0, 9999999
        for i, (pr, pg, pb) in enumerate(palette):
            d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    grid = [[None] * gw for _ in range(gh)]
    for y in range(gh):
        for x in range(gw):
            idx_p = y * gw + x
            if a_pixels[idx_p] >= 128:
                c_idx = q_pixels[idx_p]
                grid[y][x] = nearest_pal_idx(pal_raw[c_idx * 3], pal_raw[c_idx * 3 + 1], pal_raw[c_idx * 3 + 2])

    if passes > 0:
        grid = clean_grid_majority(grid, gw, gh, passes=passes)

    used_indices = {}
    for y in range(gh):
        for x in range(gw):
            c_idx = grid[y][x]
            if c_idx is not None:
                used_indices[c_idx] = used_indices.get(c_idx, 0) + 1
    if not used_indices:
        return []

    min_area = max(6, int(gw * gh * 0.0015))
    sorted_colors = sorted(
        [(c, cnt) for c, cnt in used_indices.items() if cnt >= min_area],
        key=lambda item: item[1],
        reverse=True
    )

    scale_x = final_w / gw
    scale_y = final_h / gh
    shapes_items = []
    all_foreground_mask = [[1 if grid[y][x] is not None else 0 for x in range(gw)] for y in range(gh)]

    layers_to_build = []
    for layer_order, (c_idx, _) in enumerate(sorted_colors):
        if layer_order == 0:
            layers_to_build.append((c_idx, all_foreground_mask))
        else:
            raw_mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
            layers_to_build.append((c_idx, dilate_mask_4(raw_mask, gw, gh)))

    for c_idx, mask in reversed(layers_to_build):
        polys = extract_contours(mask, gw, gh, scale_x, scale_y, off_x, off_y, epsilon=epsilon, smooth_iters=smooth_iters, round_digits=round_digits)
        if not polys:
            continue
        group_items = []
        for poly in polys:
            n = len(poly)
            if n < 3:
                continue
            group_items.append({"ty": "sh", "ks": {"a": 0, "k": {"c": True, "v": poly, "i": [[0, 0]] * n, "o": [[0, 0]] * n}}})
        if group_items:
            r, g, b = palette[c_idx]
            color_norm = [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]
            group_items.append({"ty": "fl", "c": {"a": 0, "k": color_norm}, "o": {"a": 0, "k": 100}, "r": 1})
            group_items.append({"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 100}})
            shapes_items.append({"ty": "gr", "it": group_items})
    return shapes_items


def vectorize_high_quality(img_bytes, grid_size=440, max_colors=16, epsilon=0.85, target_max=468.0, round_digits=1):
    im = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
    return vectorize_pil_image(im, grid_size=grid_size, max_colors=max_colors, epsilon=epsilon, target_max=target_max, round_digits=round_digits)


def remove_solid_bg_if_opaque(frames):
    if not frames:
        return frames
    first = frames[0].convert("RGBA")
    alpha_extrema = first.split()[3].getextrema()
    if alpha_extrema[0] < 250:
        return [f.convert("RGBA") for f in frames]

    w, h = first.size
    px = first.load()
    corners = [px[0, 0][:3], px[w - 1, 0][:3], px[0, h - 1][:3], px[w - 1, h - 1][:3]]
    bg_r = sum(c[0] for c in corners) // 4
    bg_g = sum(c[1] for c in corners) // 4
    bg_b = sum(c[2] for c in corners) // 4
    max_diff = max((c[0] - bg_r) ** 2 + (c[1] - bg_g) ** 2 + (c[2] - bg_b) ** 2 for c in corners)
    if max_diff > 900:
        return [f.convert("RGBA") for f in frames]

    cleaned = []
    for f in frames:
        rgba = f.convert("RGBA")
        data = rgba.getdata()
        new_data = []
        for r, g, b, a in data:
            if (r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2 < 1100:
                new_data.append((r, g, b, 0))
            else:
                new_data.append((r, g, b, a))
        rgba.putdata(new_data)
        cleaned.append(rgba)
    return cleaned


def extract_animation_frames(raw_bytes, is_video=False, max_frames=24):
    frames = []
    durations_ms = []

    if is_video:
        if iio is None:
            raise RuntimeError("imageio не установлен для чтения MP4/WebM анимаций")
        meta = iio.immeta(raw_bytes, plugin="pyav")
        fps = float(meta.get("fps") or 24.0)
        step_ms = 1000.0 / max(1.0, fps)
        for arr in iio.imiter(raw_bytes, plugin="pyav"):
            frames.append(Image.fromarray(arr).convert("RGBA"))
            durations_ms.append(step_ms)
    else:
        im = Image.open(io.BytesIO(raw_bytes))
        n_frames = getattr(im, "n_frames", 1)
        for idx in range(n_frames):
            im.seek(idx)
            frames.append(im.convert("RGBA").copy())
            durations_ms.append(float(im.info.get("duration", 60) or 60))

    if not frames:
        return [], 120

    total_ms = sum(durations_ms)
    total_ms = max(400.0, min(3000.0, total_ms))
    total_lottie_frames = max(30, min(180, int(round((total_ms / 1000.0) * 60.0))))

    if len(frames) > max_frames:
        step = len(frames) / float(max_frames)
        picked = [frames[int(i * step)] for i in range(max_frames)]
        frames = picked

    frames = remove_solid_bg_if_opaque(frames)
    return frames, total_lottie_frames


def wrap_lottie_with_effect(base_lottie, effect_id):
    orig_op = int(base_lottie.get("op", 120) or 120)
    orig_ip = int(base_lottie.get("ip", 0) or 0)
    orig_fr = float(base_lottie.get("fr", 60) or 60)
    dur_sec = max(0.5, min(3.0, (orig_op - orig_ip) / orig_fr))
    total_frames = max(30, min(180, int(round(dur_sec * 60.0))))

    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    orig_w = float(base_lottie.get("w", 512) or 512)
    orig_h = float(base_lottie.get("h", 512) or 512)
    fit_box = 496.0 if effect_id == "none" else 468.0
    fit_scale = min(fit_box / orig_w, fit_box / orig_h) * 100.0

    orig_layers = json.loads(json.dumps(base_lottie.get("layers", [])))
    used_inds = {lyr.get("ind") for lyr in orig_layers if isinstance(lyr.get("ind"), int)}
    ctrl_ind = (max(used_inds) + 1) if used_inds else 99999

    time_ratio = total_frames / float(max(1, orig_op - orig_ip))

    for lyr in orig_layers:
        if "parent" not in lyr or lyr["parent"] is None:
            lyr["parent"] = ctrl_ind
        lyr_ip = lyr.get("ip", orig_ip)
        lyr_op = lyr.get("op", orig_op)
        lyr["ip"] = int(round((lyr_ip - orig_ip) * time_ratio))
        lyr["op"] = max(lyr["ip"] + 1, int(round((lyr_op - orig_ip) * time_ratio)))
        lyr["st"] = int(round((lyr.get("st", orig_ip) - orig_ip) * time_ratio))

    ctrl_layer = {
        "ddd": 0, "ind": ctrl_ind, "ty": 3, "nm": "anim_controller", "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf},
            "r": {"a": 1, "k": rot_kf},
            "p": {"a": 1, "k": pos_kf},
            "a": {"a": 0, "k": [round(orig_w / 2.0, 1), round(orig_h / 2.0, 1)]},
            "s": {"a": 1, "k": [{**kf, "s": [round(kf["s"][0] * fit_scale / 100.0, 1), round(kf["s"][1] * fit_scale / 100.0, 1)]} for kf in scale_kf]}
        },
        "ao": 0, "ip": 0, "op": total_frames, "st": 0, "bm": 0
    }

    out_lottie = {
        "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": total_frames,
        "w": 512, "h": 512, "nm": "sticker", "ddd": 0,
        "assets": base_lottie.get("assets", []),
        "layers": [ctrl_layer] + orig_layers
    }
    return gzip.compress(json.dumps(out_lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)


def build_animated_gif_tgs(frames, total_frames, effect_id):
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 496.0 if effect_id == "none" else 468.0

    union_box = None
    for f in frames:
        b = f.getbbox()
        if b:
            if union_box is None:
                union_box = list(b)
            else:
                union_box[0] = min(union_box[0], b[0])
                union_box[1] = min(union_box[1], b[1])
                union_box[2] = max(union_box[2], b[2])
                union_box[3] = max(union_box[3], b[3])
    fixed_box = tuple(union_box) if union_box else None

    presets = [
        (len(frames), 180, 10, 1.35, 1),
        (min(len(frames), 18), 140, 8, 1.55, 1),
        (min(len(frames), 14), 110, 6, 1.85, 0),
        (min(len(frames), 10), 85, 5, 2.20, 0),
        (min(len(frames), 8), 68, 4, 2.60, 0),
        (min(len(frames), 6), 56, 3, 3.10, 0),
    ]

    best_tgs = None
    for max_f, grid_sz, max_c, eps, r_digits in presets:
        if len(frames) > max_f:
            step = len(frames) / float(max_f)
            sub_frames = [frames[int(i * step)] for i in range(max_f)]
        else:
            sub_frames = frames

        n_f = len(sub_frames)
        ctrl_layer = {
            "ddd": 0, "ind": 9999, "ty": 3, "nm": "anim_controller", "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_kf},
                "r": {"a": 1, "k": rot_kf},
                "p": {"a": 1, "k": pos_kf},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": scale_kf}
            },
            "ao": 0, "ip": 0, "op": total_frames, "st": 0, "bm": 0
        }

        layers = [ctrl_layer]
        for idx, frm in enumerate(sub_frames):
            shapes = vectorize_pil_image(
                frm,
                grid_size=grid_sz,
                max_colors=max_c,
                epsilon=eps,
                target_max=target_max,
                fixed_box=fixed_box,
                smooth_iters=4,
                passes=3,
                round_digits=r_digits
            )
            if not shapes:
                shapes = [{
                    "ty": "gr",
                    "it": [
                        {"ty": "rc", "p": {"a": 0, "k": [256, 256]}, "s": {"a": 0, "k": [2, 2]}, "r": {"a": 0, "k": 0}},
                        {"ty": "fl", "c": {"a": 0, "k": [0, 0, 0, 1]}, "o": {"a": 0, "k": 0}},
                        {"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 0}}
                    ]
                }]

            ip_f = int(round((idx * total_frames) / float(n_f)))
            op_f = int(round(((idx + 1) * total_frames) / float(n_f)))
            if op_f <= ip_f:
                op_f = ip_f + 1

            layers.append({
                "ddd": 0, "ind": idx + 1, "parent": 9999, "ty": 4,
                "nm": f"f_{idx}", "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [256, 256]},
                    "a": {"a": 0, "k": [256, 256]},
                    "s": {"a": 0, "k": [100, 100]}
                },
                "ao": 0, "shapes": shapes, "ip": ip_f, "op": op_f, "st": 0, "bm": 0
            })

        lottie = {
            "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": total_frames,
            "w": 512, "h": 512, "nm": "sticker", "ddd": 0, "assets": [],
            "layers": layers
        }
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs


def generate_tgs(source_entry, effect_id):
    src_type, payload = source_entry
    if src_type == "lottie":
        return wrap_lottie_with_effect(payload, effect_id)
    if src_type == "gif_frames":
        frames, total_frames = payload
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    total_frames = 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    presets = [
        (440, 16, 0.85, 1),
        (380, 12, 1.00, 1),
        (320, 10, 1.15, 0),
        (260, 8, 1.35, 0),
        (200, 6, 1.70, 0),
    ]
    target_max = 496.0 if effect_id == "none" else 468.0

    best_tgs = None
    for grid_sz, max_c, eps, r_digits in presets:
        shapes = vectorize_high_quality(payload, grid_size=grid_sz, max_colors=max_c, epsilon=eps, target_max=target_max, round_digits=r_digits)
        lottie = {
            "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": total_frames,
            "w": 512, "h": 512, "nm": "sticker", "ddd": 0, "assets": [],
            "layers": [{
                "ddd": 0, "ind": 1, "ty": 4, "nm": "vector_layer", "sr": 1,
                "ks": {"o": {"a": 1, "k": op_kf}, "r": {"a": 1, "k": rot_kf}, "p": {"a": 1, "k": pos_kf}, "a": {"a": 0, "k": [256, 256]}, "s": {"a": 1, "k": scale_kf}},
                "ao": 0, "shapes": shapes, "ip": 0, "op": total_frames, "st": 0, "bm": 0
            }]
        }
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs
