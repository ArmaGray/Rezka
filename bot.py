import os
import json
import gzip
import time
import threading
import urllib.request
from http.server import HTTPServer, BaseHTTPRequestHandler

try:
    import cairosvg
except Exception:
    cairosvg = None

from effects import STANDARD_EFFECTS, EMOTION_EFFECTS, ALL_EFFECTS
from vectorizer import extract_animation_frames, generate_tgs


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        pass


def start_health_server():
    port = int(os.environ.get("PORT", "10000"))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()


start_health_server()

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
DEFAULT_ALLOWED = {473133388, 6829293240}
env_users = os.environ.get("ALLOWED_USERS", "").strip()
if env_users:
    for uid in env_users.split(","):
        if uid.strip().isdigit():
            DEFAULT_ALLOWED.add(int(uid.strip()))

ALLOWED_USERS = DEFAULT_ALLOWED
USER_IMAGES = {}


def tg_request(method, data=None, files=None):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/{method}"
    if files:
        boundary = f"----WebKitFormBoundary{int(time.time() * 1000)}"
        body = bytearray()
        if data:
            for k, v in data.items():
                body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
        for field_name, (filename, content, mime) in files.items():
            body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n".encode("utf-8"))
            body.extend(content)
            body.extend(b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode("utf-8"))
        req = urllib.request.Request(url, data=bytes(body), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    else:
        req = urllib.request.Request(url, data=json.dumps(data or {}).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_tg_file(file_id):
    info = tg_request("getFile", {"file_id": file_id})
    file_path = info["result"]["file_path"]
    with urllib.request.urlopen(f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}", timeout=45) as resp:
        return resp.read(), file_path


def extract_custom_emoji_file_id(msg):
    for field in ("entities", "caption_entities"):
        for ent in msg.get(field, []):
            if ent.get("type") == "custom_emoji" and ent.get("custom_emoji_id"):
                ce_id = ent["custom_emoji_id"]
                res = tg_request("getCustomEmojiStickers", {"custom_emoji_ids": [ce_id]})
                stickers = res.get("result", [])
                if stickers:
                    stk = stickers[0]
                    if stk.get("is_animated"):
                        return stk["file_id"], "tgs"
                    if stk.get("is_video"):
                        return stk["file_id"], "video_anim"
                    return stk["file_id"], "raster"
    return None, None


def build_keyboard(cat="std", page=0):
    effects_list = EMOTION_EFFECTS if cat == "emo" else STANDARD_EFFECTS
    badge = "🩷" if cat == "emo" else "🔵"
    per_page = 10
    total_pages = (len(effects_list) + per_page - 1) // per_page
    page = max(0, min(page, total_pages - 1))
    chunk = effects_list[page * per_page:(page + 1) * per_page]
    rows = [
        [
            {"text": f"🔵 Обычные ({len(STANDARD_EFFECTS)})" + (" •" if cat == "std" else ""), "callback_data": "cat:std:0"},
            {"text": f"🩷 Эмоции ({len(EMOTION_EFFECTS)})" + (" •" if cat == "emo" else ""), "callback_data": "cat:emo:0"},
        ],
        [
            {"text": "⚪️ Без анимации (только вектор)", "callback_data": "eff:none"}
        ]
    ]
    for i in range(0, len(chunk), 2):
        rows.append([{"text": f"{badge} {lbl}", "callback_data": f"eff:{eid}"} for eid, lbl in chunk[i:i + 2]])
    nav = []
    if page > 0:
        nav.append({"text": "◀️ Назад", "callback_data": f"cat:{cat}:{page - 1}"})
    nav.append({"text": f"{badge} {page + 1}/{total_pages}", "callback_data": "noop"})
    if page < total_pages - 1:
        nav.append({"text": "Вперёд ▶️", "callback_data": f"cat:{cat}:{page + 1}"})
    rows.append(nav)
    return {"inline_keyboard": rows}


def get_menu_text(cat="std", extra_note=""):
    head = "✅ Файл готов! Выберите анимацию или векторизацию без движения:"
    if extra_note:
        head = f"✅ {extra_note}\nВыберите анимацию или сохранение без изменений:"
    return (
        f"{head}\n\n"
        f"🔵 Обычные эффекты — {len(STANDARD_EFFECTS)} шт." + (" (активно)" if cat == "std" else "") + "\n"
        f"🩷 Эмоции — {len(EMOTION_EFFECTS)} шт." + (" (активно)" if cat == "emo" else "")
    )


def handle_update(upd):
    try:
        if "message" in upd:
            msg = upd["message"]
            uid = msg.get("from", {}).get("id")
            chat_id = msg["chat"]["id"]
            if uid not in ALLOWED_USERS:
                return

            if msg.get("text", "").startswith("/start"):
                tg_request("sendMessage", {
                    "chat_id": chat_id,
                    "text": (
                        "👋 Отправьте мне:\n"
                        "• Картинку (PNG, WEBP, JPG, SVG)\n"
                        "• Гифку (GIF или MP4-анимацию)\n"
                        "• Любой стикер или премиум-эмодзи в сообщении\n"
                        "• Готовый JSON (Lottie) или .TGS\n\n"
                        "Я векторизую его в .TGS без анимации или наложу любой из 70 эффектов (60 FPS)."
                    )
                })
                return

            file_id, mode = None, None
            if "photo" in msg:
                file_id, mode = msg["photo"][-1]["file_id"], "raster"
            elif "animation" in msg:
                anim = msg["animation"]
                mime = anim.get("mime_type", "").lower()
                fname = anim.get("file_name", "").lower()
                if fname.endswith(".gif") or "gif" in mime:
                    file_id, mode = anim["file_id"], "gif"
                else:
                    file_id, mode = anim["file_id"], "video_anim"
            elif "document" in msg:
                doc = msg["document"]
                mime, fname = doc.get("mime_type", "").lower(), doc.get("file_name", "").lower()
                if fname.endswith(".json") or "json" in mime:
                    file_id, mode = doc["file_id"], "json"
                elif fname.endswith(".tgs") or "tgsticker" in mime:
                    file_id, mode = doc["file_id"], "tgs"
                elif fname.endswith(".svg") or "svg" in mime:
                    file_id, mode = doc["file_id"], "svg"
                elif fname.endswith(".gif") or "gif" in mime:
                    file_id, mode = doc["file_id"], "gif"
                elif fname.endswith((".mp4", ".webm")) or mime.startswith("video/"):
                    file_id, mode = doc["file_id"], "video_anim"
                elif mime.startswith("image/") or fname.endswith((".png", ".jpg", ".jpeg", ".webp")):
                    file_id, mode = doc["file_id"], "raster"
            elif "sticker" in msg:
                stk = msg["sticker"]
                if stk.get("is_animated"):
                    file_id, mode = stk["file_id"], "tgs"
                elif stk.get("is_video"):
                    file_id, mode = stk["file_id"], "video_anim"
                else:
                    file_id, mode = stk["file_id"], "raster"
            else:
                file_id, mode = extract_custom_emoji_file_id(msg)

            if file_id:
                wait_msg = tg_request("sendMessage", {"chat_id": chat_id, "text": "⏳ Читаю и подготавливаю кадры..."})
                raw_bytes, fpath = download_tg_file(file_id)
                fpath_l = fpath.lower()
                extra_note = ""

                if mode == "json" or fpath_l.endswith(".json"):
                    USER_IMAGES[uid] = ("lottie", json.loads(raw_bytes.decode("utf-8")))
                    extra_note = "Lottie JSON загружен!"
                elif mode == "tgs" or fpath_l.endswith(".tgs"):
                    USER_IMAGES[uid] = ("lottie", json.loads(gzip.decompress(raw_bytes).decode("utf-8")))
                    extra_note = "Анимированный .TGS загружен!"
                elif mode == "gif" or fpath_l.endswith(".gif"):
                    frames, total_f = extract_animation_frames(raw_bytes, is_video=False, max_frames=24)
                    if len(frames) > 1:
                        USER_IMAGES[uid] = ("gif_frames", (frames, total_f))
                        extra_note = f"GIF загружен ({len(frames)} кадров)!"
                    else:
                        USER_IMAGES[uid] = ("raster", raw_bytes)
                elif mode == "video_anim" or fpath_l.endswith((".mp4", ".webm")):
                    frames, total_f = extract_animation_frames(raw_bytes, is_video=True, max_frames=24)
                    if not frames:
                        tg_request("editMessageText", {
                            "chat_id": chat_id,
                            "message_id": wait_msg["result"]["message_id"],
                            "text": "❌ Не удалось извлечь кадры из видео-стикера / MP4."
                        })
                        return
                    USER_IMAGES[uid] = ("gif_frames", (frames, total_f))
                    extra_note = f"Анимация загружена ({len(frames)} кадров)!"
                elif mode == "svg" or fpath_l.endswith(".svg"):
                    if cairosvg is None:
                        tg_request("editMessageText", {
                            "chat_id": chat_id,
                            "message_id": wait_msg["result"]["message_id"],
                            "text": "❌ SVG не поддерживается (нет cairosvg). Отправьте PNG или JSON."
                        })
                        return
                    USER_IMAGES[uid] = ("raster", cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512))
                else:
                    USER_IMAGES[uid] = ("raster", raw_bytes)

                tg_request("editMessageText", {
                    "chat_id": chat_id,
                    "message_id": wait_msg["result"]["message_id"],
                    "text": get_menu_text("std", extra_note=extra_note),
                    "reply_markup": build_keyboard("std", 0)
                })

        elif "callback_query" in upd:
            cq = upd["callback_query"]
            uid, cq_id, data = cq["from"]["id"], cq["id"], cq.get("data", "")
            msg = cq.get("message", {})
            chat_id, msg_id = msg.get("chat", {}).get("id"), msg.get("message_id")
            if uid not in ALLOWED_USERS:
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "⛔ Нет доступа", "show_alert": True})
                return
            if data == "noop":
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                return
            if data.startswith("cat:"):
                _, cat, page_str = data.split(":", 2)
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                tg_request("editMessageText", {"chat_id": chat_id, "message_id": msg_id, "text": get_menu_text(cat), "reply_markup": build_keyboard(cat, int(page_str))})
                return
            if data.startswith("eff:"):
                eff_id = data.split(":", 1)[1]
                if uid not in USER_IMAGES:
                    tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "⚠️ Сначала отправьте картинку, гифку или стикер!", "show_alert": True})
                    return
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "🎬 Собираю векторный .TGS..."})
                tgs_bytes = generate_tgs(USER_IMAGES[uid], eff_id)
                kb_size = len(tgs_bytes) / 1024.0
                cat_id, eff_label = ALL_EFFECTS.get(eff_id, ("std", eff_id))
                if eff_id == "none":
                    caption_text = f"{eff_label} ({kb_size:.1f} КБ, TGS)"
                    menu_cat = "std"
                else:
                    cat_badge = "🩷 Эмоция" if cat_id == "emo" else "🔵 Обычный"
                    caption_text = f"{cat_badge}: {eff_label} ({kb_size:.1f} КБ, 60 FPS)"
                    menu_cat = cat_id
                tg_request("sendSticker", data={"chat_id": chat_id}, files={"sticker": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")})
                tg_request("sendMessage", {"chat_id": chat_id, "text": caption_text, "reply_markup": build_keyboard(menu_cat, 0)})
    except Exception as e:
        print("Update handler error:", e)


def run_bot():
    if not BOT_TOKEN:
        while True:
            time.sleep(60)
    try:
        tg_request("deleteWebhook", {"drop_pending_updates": True})
    except Exception:
        pass
    offset = 0
    while True:
        try:
            updates = tg_request("getUpdates", {"offset": offset, "timeout": 25})
            for upd in updates.get("result", []):
                offset = upd["update_id"] + 1
                threading.Thread(target=handle_update, args=(upd,), daemon=True).start()
        except Exception as e:
            print("Loop error:", e)
            time.sleep(1)


if __name__ == "__main__":
    run_bot()
