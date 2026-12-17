import json
import gzip
import math

STANDARD_EFFECTS = [
    ("pulse", "💓 Пульс"), ("bounce", "🏀 Прыжок"), ("spin", "🌀 Вращение"),
    ("shake", "🫨 Тряска"), ("float", "🎈 Парение"), ("jelly", "🍮 Желе"),
    ("pendulum", "🔔 Маятник"), ("heartbeat", "❤️ Сердцебиение"), ("wobble", "🥴 Покачивание"),
    ("zoom_in", "🔍 Наезд"), ("zoom_out", "🔭 Отдаление"), ("swing", "🪢 Качели"),
    ("tada", "🎉 Та-дам!"), ("rubber", "🧶 Резинка"), ("jello_h", "🌊 Волна по X"),
    ("jello_v", "🌋 Волна по Y"), ("flip_h", "🪞 Отражение X"), ("flip_v", "🙃 Отражение Y"),
    ("pop", "💥 Всплытие"), ("drop", "⬇️ Падение"), ("rise", "⬆️ Взлёт"),
    ("slide_l", "⬅️ Выезд слева"), ("slide_r", "➡️ Выезд справа"), ("spin_pulse", "💫 Вихрь-пульс"),
    ("twist", "🌪 Скручивание"), ("dance", "💃 Танец"), ("vibrate", "📳 Вибрация"),
    ("glitch", "👾 Глитч"), ("blink", "✨ Мерцание"), ("fade_pulse", "👻 Призрак"),
    ("breathe", "🧘 Дыхание"), ("nod", "🙂 Кивок"), ("headshake", "🙅 Нет-нет"),
    ("hop", "🐇 Подскок"), ("roll", "🛞 Перекат"), ("orbit", "🪐 Орбита"),
    ("figure8", "♾ Восьмёрка"), ("zigzag", "⚡ Зигзаг"), ("spiral", "🐚 Спираль"),
    ("spring", "🌀 Пружина"), ("squash", "🥞 Сплющивание"), ("stretch", "🦒 Вытягивание"),
    ("tilt_l", "↖️ Наклон влево"), ("tilt_r", "↗️ Наклон вправо"), ("drunk", "🍻 Шатание"),
    ("alarm", "⏰ Будильник"), ("rocket", "🚀 Ракета"), ("ufo", "🛸 НЛО"),
    ("phantom", "🌫 Растворение"), ("party", "🥳 Вечеринка"),
]

EMOTION_EFFECTS = [
    ("emo_anger", "😡 Злость"), ("emo_excitement", "😬 Волнение"), ("emo_fear", "😱 Страх"),
    ("emo_joy", "😄 Радость"), ("emo_sadness", "😢 Грусть"), ("emo_surprise", "😲 Удивление"),
    ("emo_fatigue", "😩 Усталость"), ("emo_impatience", "😤 Нетерпение"), ("emo_shyness", "😳 Смущение"),
    ("emo_pride", "😎 Гордость"), ("emo_disgust", "🤢 Отвращение"), ("emo_boredom", "🥱 Скука"),
    ("emo_panic", "🤯 Паника"), ("emo_relief", "😮‍💨 Облегчение"), ("emo_curiosity", "🧐 Любопытство"),
    ("emo_suspicion", "🤨 Подозрительность"), ("emo_resolve", "😠 Решимость"), ("emo_offense", "😒 Обида"),
    ("emo_confusion", "😵‍💫 Растерянность"), ("emo_delight", "🤩 Восторг"),
]

ALL_EFFECTS = {"none": ("static", "⚪️ Без анимации")}
for eid, lbl in STANDARD_EFFECTS:
    ALL_EFFECTS[eid] = ("std", lbl)
for eid, lbl in EMOTION_EFFECTS:
    ALL_EFFECTS[eid] = ("emo", lbl)

def clamp_to_canvas(px, py, sx, sy, rot_deg, base_radius=234.0, margin=10.0):
    rad = math.radians(abs(rot_deg))
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    rx = base_radius * (abs(sx) / 100.0)
    ry = base_radius * (abs(sy) / 100.0)
    half_w, half_h = rx * c + ry * s, rx * s + ry * c
    limit = 256.0 - margin
    if half_w > limit and half_w > 0:
        k = limit / half_w
        sx *= k; sy *= k; half_w *= k; half_h *= k
    if half_h > limit and half_h > 0:
        k = limit / half_h
        sx *= k; sy *= k; half_w *= k; half_h *= k
    min_x, max_x = margin + half_w, 512.0 - margin - half_w
    min_y, max_y = margin + half_h, 512.0 - margin - half_h
    px = max(min_x, min(max_x, px)) if min_x <= max_x else 256.0
    py = max(min_y, min(max_y, py)) if min_y <= max_y else 256.0
    return px, py, sx, sy

def build_keyframes(effect_id, total_frames=120):
    if effect_id == "none":
        pos_kf = [{"t": 0, "s": [256.0, 256.0], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}}, {"t": total_frames, "s": [256.0, 256.0]}]
        scale_kf = [{"t": 0, "s": [100.0, 100.0], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}}, {"t": total_frames, "s": [100.0, 100.0]}]
        rot_kf = [{"t": 0, "s": [0.0], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}}, {"t": total_frames, "s": [0.0]}]
        op_kf = [{"t": 0, "s": [100.0], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}}, {"t": total_frames, "s": [100.0]}]
        return pos_kf, scale_kf, rot_kf, op_kf

    steps = 40
    pos_kf, scale_kf, rot_kf, op_kf = [], [], [], []
    for i in range(steps + 1):
        t = int(round(i * total_frames / steps))
        p = i / steps
        ang = 2.0 * math.pi * p
        px, py, sx, sy, rot, op = 256.0, 256.0, 100.0, 100.0, 0.0, 100.0
        if effect_id == "pulse": sx = sy = 100.0 + 14.0 * math.sin(ang * 2)
        elif effect_id == "bounce":
            py = 256.0 - 42.0 * abs(math.sin(ang * 2))
            sq = math.cos(ang * 4)
            sx, sy = 100.0 + 11.0 * sq, 100.0 - 11.0 * sq
        elif effect_id == "spin": rot, sx, sy = 360.0 * p, 88.0, 88.0
        elif effect_id == "shake": px, rot = 256.0 + 24.0 * math.sin(ang * 8), 7.0 * math.sin(ang * 8)
        elif effect_id == "float": py, rot = 256.0 + 26.0 * math.sin(ang), 6.0 * math.cos(ang)
        elif effect_id == "jelly": sx, sy = 100.0 + 18.0 * math.sin(ang * 3), 100.0 - 18.0 * math.sin(ang * 3)
        elif effect_id == "pendulum": rot, px = 24.0 * math.sin(ang * 2), 256.0 + 16.0 * math.sin(ang * 2)
        elif effect_id == "heartbeat":
            beat = math.exp(-((p * 2 % 1 - 0.25) ** 2) / 0.01) + 0.65 * math.exp(-((p * 2 % 1 - 0.45) ** 2) / 0.01)
            sx = sy = 96.0 + 18.0 * beat
        elif effect_id == "wobble": px, rot = 256.0 + 28.0 * math.sin(ang * 2), 16.0 * math.sin(ang * 2)
        elif effect_id == "zoom_in": sx = sy = 78.0 + 28.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "zoom_out": sx = sy = 108.0 - 28.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "swing": rot, px = 22.0 * math.sin(ang), 256.0 + 24.0 * math.sin(ang)
        elif effect_id == "tada": sx = sy = 98.0 + 14.0 * math.sin(ang * 2); rot = 15.0 * math.sin(ang * 6)
        elif effect_id == "rubber": sx, sy = 100.0 + 24.0 * math.sin(ang * 2), 100.0 - 20.0 * math.sin(ang * 2)
        elif effect_id == "jello_h": px, sx = 256.0 + 30.0 * math.sin(ang * 3), 100.0 + 14.0 * math.cos(ang * 3)
        elif effect_id == "jello_v": py, sy = 256.0 + 30.0 * math.sin(ang * 3), 100.0 + 14.0 * math.cos(ang * 3)
        elif effect_id == "flip_h":
            sx = 100.0 * math.cos(ang)
            if abs(sx) < 6: sx = 6.0 if sx >= 0 else -6.0
        elif effect_id == "flip_v":
            sy = 100.0 * math.cos(ang)
            if abs(sy) < 6: sy = 6.0 if sy >= 0 else -6.0
        elif effect_id == "pop": sx = sy = 98.0 + 22.0 * math.sin(ang * 2) * math.exp(-p * 1.4)
        elif effect_id == "drop": py = 256.0 - 52.0 * abs(math.cos(ang))
        elif effect_id == "rise": py = 256.0 + 48.0 * math.cos(ang)
        elif effect_id == "slide_l": px = 256.0 - 48.0 * math.sin(ang)
        elif effect_id == "slide_r": px = 256.0 + 48.0 * math.sin(ang)
        elif effect_id == "spin_pulse": rot, sx = 360.0 * p, 86.0 + 14.0 * math.sin(ang * 2); sy = sx
        elif effect_id == "twist": rot, sx = 28.0 * math.sin(ang * 2), 100.0 + 14.0 * math.cos(ang * 2)
        elif effect_id == "dance": px, py, rot = 256.0 + 26.0 * math.sin(ang * 2), 256.0 - 22.0 * abs(math.cos(ang * 2)), 16.0 * math.sin(ang * 2)
        elif effect_id == "vibrate": px, py = 256.0 + 14.0 * math.sin(ang * 12), 256.0 + 14.0 * math.cos(ang * 12)
        elif effect_id == "glitch":
            px = 256.0 + (28.0 if (i % 4 == 1) else (-24.0 if i % 6 == 2 else 0.0))
            sx = 112.0 if (i % 5 == 0) else 96.0
        elif effect_id == "blink": op = 45.0 + 55.0 * math.cos(ang * 3)
        elif effect_id == "fade_pulse": op = 40.0 + 60.0 * (0.5 + 0.5 * math.cos(ang * 2)); sx = sy = 94.0 + 12.0 * math.sin(ang * 2)
        elif effect_id == "breathe": sx = sy = 92.0 + 14.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "nod": py, sy = 256.0 + 28.0 * math.sin(ang * 3), 100.0 - 12.0 * math.sin(ang * 3)
        elif effect_id == "headshake": px, rot = 256.0 + 28.0 * math.sin(ang * 4), 8.0 * math.sin(ang * 4)
        elif effect_id == "hop": py, px = 256.0 - 40.0 * abs(math.sin(ang * 3)), 256.0 + 24.0 * math.sin(ang)
        elif effect_id == "roll": px, rot = 256.0 + 40.0 * math.sin(ang), 45.0 * math.sin(ang)
        elif effect_id == "orbit": px, py = 256.0 + 30.0 * math.cos(ang), 256.0 + 30.0 * math.sin(ang)
        elif effect_id == "figure8": px, py = 256.0 + 36.0 * math.sin(ang), 256.0 + 24.0 * math.sin(ang * 2)
        elif effect_id == "zigzag": px, py = 256.0 + 32.0 * math.sin(ang * 2), 256.0 + 26.0 * math.cos(ang * 4)
        elif effect_id == "spiral": r = 32.0 * math.sin(ang); px, py = 256.0 + r * math.cos(ang * 2), 256.0 + r * math.sin(ang * 2)
        elif effect_id == "spring": py = 256.0 + 38.0 * math.sin(ang * 3) * (1.0 - 0.35 * p); sy = 100.0 + 18.0 * math.cos(ang * 3)
        elif effect_id == "squash": sx = 100.0 + 24.0 * (0.5 - 0.5 * math.cos(ang * 2)); sy = 100.0 - 22.0 * (0.5 - 0.5 * math.cos(ang * 2))
        elif effect_id == "stretch": sx = 100.0 - 20.0 * (0.5 - 0.5 * math.cos(ang * 2)); sy = 100.0 + 24.0 * (0.5 - 0.5 * math.cos(ang * 2))
        elif effect_id == "tilt_l": rot, px = -24.0 * (0.5 - 0.5 * math.cos(ang)), 256.0 - 16.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "tilt_r": rot, px = 24.0 * (0.5 - 0.5 * math.cos(ang)), 256.0 + 16.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "drunk": px, py, rot = 256.0 + 30.0 * math.sin(ang), 256.0 + 18.0 * math.cos(ang * 2), 20.0 * math.sin(ang + 0.5)
        elif effect_id == "alarm": rot, py = 20.0 * math.sin(ang * 10), 256.0 - 18.0 * abs(math.sin(ang * 5))
        elif effect_id == "rocket": py, px = 256.0 - 46.0 * (0.5 - 0.5 * math.cos(ang)), 256.0 + 10.0 * math.sin(ang * 10)
        elif effect_id == "ufo": px, py, rot = 256.0 + 38.0 * math.sin(ang), 256.0 + 18.0 * math.sin(ang * 3), 14.0 * math.cos(ang)
        elif effect_id == "phantom": op, py = 30.0 + 70.0 * (0.5 + 0.5 * math.cos(ang)), 256.0 - 26.0 * math.sin(ang)
        elif effect_id == "party": sx = sy = 96.0 + 16.0 * math.sin(ang * 4); rot, py = 18.0 * math.sin(ang * 2), 256.0 - 24.0 * abs(math.sin(ang * 2))
        elif effect_id.startswith("emo_"):
            if effect_id == "emo_anger":
                sw = 0.5 - 0.5 * math.cos(ang)
                px, py = 256.0 + (11.0 + 13.0 * sw) * math.sin(ang * 16), 256.0 + 7.0 * math.cos(ang * 14) - 8.0 * sw
                sx, sy, rot = 100.0 + 14.0 * sw, 100.0 + 11.0 * sw, 6.0 * math.sin(ang * 16)
            elif effect_id == "emo_excitement":
                b = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(ang * 2))
                px, py = 256.0 + 12.0 * b * math.sin(ang * 18), 256.0 + 6.0 * b * math.cos(ang * 15)
                sx, sy, rot = 100.0 - 6.0 * b, 100.0 + 7.0 * b, 5.0 * b * math.sin(ang * 18)
            elif effect_id == "emo_fear":
                crouch = math.sin(ang * 0.5)
                py, sx, sy = 256.0 + 28.0 * crouch, 100.0 + 12.0 * crouch, 100.0 - 18.0 * crouch
                px = 256.0 + 7.0 * math.sin(ang * 18) * crouch
            elif effect_id == "emo_joy":
                bw, sw = abs(math.sin(ang * 3)), math.cos(ang * 6)
                py, sx, sy, rot = 256.0 - 42.0 * bw, 100.0 + 12.0 * sw, 100.0 - 12.0 * sw, 11.0 * math.sin(ang * 3)
            elif effect_id == "emo_sadness":
                d = 0.5 - 0.5 * math.cos(ang)
                py, sx, sy, rot = 256.0 + 34.0 * d, 100.0 + 16.0 * d, 100.0 - 20.0 * d, -12.0 * d
            elif effect_id == "emo_surprise":
                e = math.sin(ang * 0.5) ** 2
                py, sx, sy = 256.0 - 42.0 * e, 100.0 - 14.0 * e, 100.0 + 18.0 * e
            elif effect_id == "emo_fatigue":
                dr, lu = math.sin(ang), math.sin(ang * 2)
                px, py, rot = 256.0 + 26.0 * dr, 256.0 + 22.0 + 10.0 * abs(lu), 15.0 * dr
                sx, sy = 108.0, 88.0
            elif effect_id == "emo_impatience":
                tp = abs(math.sin(ang * 6))
                py, rot = 256.0 - 16.0 * tp, 9.0 * math.sin(ang * 6)
            elif effect_id == "emo_shyness":
                sh = 0.5 - 0.5 * math.cos(ang)
                sx = sy = 100.0 - 20.0 * sh
                px, py, rot = 256.0 - 22.0 * sh, 256.0 + 24.0 * sh, -15.0 * sh
            elif effect_id == "emo_pride":
                pf = 0.5 - 0.5 * math.cos(ang)
                py, sx, sy, rot = 256.0 - 28.0 * pf, 100.0 - 7.0 * pf, 100.0 + 16.0 * pf, -11.0 * pf
            elif effect_id == "emo_disgust":
                e = 0.5 - 0.5 * math.cos(ang)
                px, py, rot = 256.0 - 34.0 * e, 256.0 - 14.0 * e, -20.0 * e
            elif effect_id == "emo_boredom":
                sw = math.sin(ang)
                rot, px, py = 16.0 * sw, 256.0 + 22.0 * sw, 256.0 + 10.0 * abs(sw)
            elif effect_id == "emo_panic":
                px, py, rot = 256.0 + 36.0 * math.sin(ang * 3), 256.0 - 22.0 * abs(math.sin(ang * 6)), 22.0 * math.cos(ang * 3)
            elif effect_id == "emo_relief":
                e = 0.5 - 0.5 * math.cos(ang)
                py, sx, sy = 256.0 + 26.0 * e, 100.0 + 18.0 * e, 100.0 - 18.0 * e
            elif effect_id == "emo_curiosity":
                pk = 0.5 - 0.5 * math.cos(ang)
                px, py, rot = 256.0 + 26.0 * pk, 256.0 - 18.0 * pk, 19.0 * pk
            elif effect_id == "emo_suspicion":
                sq = 0.5 - 0.5 * math.cos(ang)
                px, py, rot = 256.0 + 22.0 * sq, 256.0 - 14.0 * sq, 12.0 * sq
            elif effect_id == "emo_resolve":
                k = math.sin(ang)
                px, rot = 256.0 + 32.0 * k, 16.0 * k
            elif effect_id == "emo_offense":
                k = 0.5 - 0.5 * math.cos(ang)
                px, rot = 256.0 - 26.0 * k, -18.0 * k
            elif effect_id == "emo_confusion":
                rot, px = 18.0 * math.sin(ang * 2), 256.0 + 16.0 * math.sin(ang * 2)
            elif effect_id == "emo_delight":
                jp, sq = abs(math.sin(ang * 3)), math.cos(ang * 6)
                py, sx, sy, rot = 256.0 - 48.0 * jp, 100.0 - 15.0 * jp + 12.0 * sq, 100.0 + 18.0 * jp - 12.0 * sq, 16.0 * math.sin(ang * 3)

        px, py, sx, sy = clamp_to_canvas(px, py, sx, sy, rot)
        pos_kf.append({"t": t, "s": [round(px, 1), round(py, 1)], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}})
        scale_kf.append({"t": t, "s": [round(sx, 1), round(sy, 1)], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}})
        rot_kf.append({"t": t, "s": [round(rot, 1)], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}})
        op_kf.append({"t": t, "s": [round(op, 1)], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}})

    pos_kf[-1] = {"t": total_frames, "s": pos_kf[0]["s"]}
    scale_kf[-1] = {"t": total_frames, "s": scale_kf[0]["s"]}
    rot_kf[-1] = {"t": total_frames, "s": rot_kf[0]["s"]}
    op_kf[-1] = {"t": total_frames, "s": op_kf[0]["s"]}
    return pos_kf, scale_kf, rot_kf, op_kf

def wrap_lottie_with_effect(base_lottie, effect_id):
    if effect_id == "none":
        out_lottie = json.loads(json.dumps(base_lottie))
        out_lottie["tgs"] = 1
        out_lottie["w"] = 512
        out_lottie["h"] = 512
        return gzip.compress(json.dumps(out_lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)

    total_frames = int(base_lottie.get("op", 120) or 120)
    if total_frames < 10:
        total_frames = 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    orig_w = float(base_lottie.get("w", 512) or 512)
    orig_h = float(base_lottie.get("h", 512) or 512)
    fit_scale = min(468.0 / orig_w, 468.0 / orig_h) * 100.0

    orig_layers = json.loads(json.dumps(base_lottie.get("layers", [])))
    used_inds = {lyr.get("ind") for lyr in orig_layers if isinstance(lyr.get("ind"), int)}
    ctrl_ind = (max(used_inds) + 1) if used_inds else 99999

    for lyr in orig_layers:
        if "parent" not in lyr or lyr["parent"] is None:
            lyr["parent"] = ctrl_ind

    ctrl_layer = {
        "ddd": 0, "ind": ctrl_ind, "ty": 3, "nm": "anim_controller", "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf},
            "r": {"a": 1, "k": rot_kf},
            "p": {"a": 1, "k": pos_kf},
            "a": {"a": 0, "k": [round(orig_w / 2.0, 1), round(orig_h / 2.0, 1)]},
            "s": {"a": 1, "k": [{**kf, "s": [round(kf["s"][0] * fit_scale / 100.0, 1), round(kf["s"][1] * fit_scale / 100.0, 1)]} for kf in scale_kf]}
        },
        "ao": 0, "ip": base_lottie.get("ip", 0), "op": total_frames, "st": 0, "bm": 0
    }

    out_lottie = {
        "tgs": 1, "v": base_lottie.get("v", "5.7.4"), "fr": base_lottie.get("fr", 60),
        "ip": base_lottie.get("ip", 0), "op": total_frames,
        "w": 512, "h": 512, "nm": "sticker", "ddd": 0,
        "assets": base_lottie.get("assets", []),
        "layers": [ctrl_layer] + orig_layers
    }
    return gzip.compress(json.dumps(out_lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
