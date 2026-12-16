import asyncio
import gc
import io
import logging
import os
import re
import tempfile
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.filters import BaseFilter, Command
from aiogram.types import BufferedInputFile, FSInputFile, Message
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from PIL import Image

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
WEBHOOK_URL = os.getenv("RENDER_EXTERNAL_URL", os.getenv("WEBHOOK_URL", "")).rstrip("/")
PORT = int(os.getenv("PORT", 10000))
WEBHOOK_PATH = "/webhook"

ALLOWED_USERS = {473133388, 6829293240}
ALPHA_THRESHOLD = 15
CANVAS_SIZE = 512
MAX_TG_DOWNLOAD_BYTES = 20 * 1024 * 1024  # 20 МБ лимит Telegram Bot API на скачивание ботом
MAX_TG_UPLOAD_BYTES = 48 * 1024 * 1024    # 48 МБ лимит Telegram Bot API на отправку ботом

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Храним очередь или последний архив пользователя
user_tasks: Dict[int, dict] = {}


class IsAllowedUser(BaseFilter):
    async def __call__(self, message: Message) -> bool:
        return message.from_user is not None and message.from_user.id in ALLOWED_USERS


def trim_and_fit_512(rgba_array: np.ndarray) -> Optional[bytes]:
    if rgba_array.size == 0 or rgba_array.shape[2] < 4:
        return None

    alpha = rgba_array[:, :, 3]
    mask = alpha >= ALPHA_THRESHOLD

    if not np.any(mask):
        return None

    ys, xs = np.where(mask)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1

    cropped = rgba_array[y_min:y_max, x_min:x_max].copy()
    cropped[cropped[:, :, 3] < ALPHA_THRESHOLD] = 0

    h, w = cropped.shape[:2]
    if h == 0 or w == 0:
        return None

    scale = CANVAS_SIZE / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 4), dtype=np.uint8)
    offset_x = (CANVAS_SIZE - new_w) // 2
    offset_y = (CANVAS_SIZE - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized

    ok, encoded = cv2.imencode(
        ".png",
        cv2.cvtColor(canvas, cv2.COLOR_RGBA2BGRA),
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not ok:
        return None
    return encoded.tobytes()


def extract_objects_by_count(
    image_bytes: bytes, target_count: int, expected_rows: Optional[int] = None
) -> List[bytes]:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgra = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if bgra is None or bgra.ndim < 3 or bgra.shape[2] < 4:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
        rgba = np.array(pil_img)
    else:
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)

    img_h, img_w = rgba.shape[:2]
    alpha = rgba[:, :, 3]

    binary_mask = (alpha >= ALPHA_THRESHOLD).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    components = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < 15:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cy = y + h / 2.0
        cx = x + w / 2.0
        components.append((area, x, y, w, h, cx, cy, label_id))

    components.sort(key=lambda item: item[0], reverse=True)
    selected = components[:target_count]

    if selected:
        if expected_rows and expected_rows > 1:
            row_height = img_h / expected_rows
            selected.sort(key=lambda c: (int(c[6] // row_height), c[5]))
        else:
            avg_h = sum(c[4] for c in selected) / len(selected)
            row_tolerance = max(20, int(avg_h * 0.5))
            selected.sort(key=lambda c: (int(c[6] // row_tolerance), c[5]))

    results = []
    for _, x, y, w, h, _, _, label_id in selected:
        obj_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        sub_mask = labels[y : y + h, x : x + w] == label_id
        obj_rgba[sub_mask] = rgba[y : y + h, x : x + w][sub_mask]

        png_bytes = trim_and_fit_512(obj_rgba)
        if png_bytes:
            results.append(png_bytes)

    return results


def slice_image_by_grid_fallback(image_bytes: bytes, cols: int, rows: int) -> List[bytes]:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgra = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if bgra is None or bgra.ndim < 3 or bgra.shape[2] < 4:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
        rgba = np.array(pil_img)
    else:
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)

    img_h, img_w = rgba.shape[:2]
    results = []
    for r in range(rows):
        y1 = int(round(r * img_h / rows))
        y2 = int(round((r + 1) * img_h / rows))
        for c in range(cols):
            x1 = int(round(c * img_w / cols))
            x2 = int(round((c + 1) * img_w / cols))
            cell = rgba[y1:y2, x1:x2]
            png_bytes = trim_and_fit_512(cell)
            if png_bytes:
                results.append(png_bytes)

    return results


def process_single_sheet_sync(raw_bytes: bytes, target_count: int, cols: int, rows: int) -> Tuple[List[bytes], bool]:
    stickers = extract_objects_by_count(raw_bytes, target_count, expected_rows=rows)
    used_fallback = False
    if len(stickers) < target_count:
        stickers = slice_image_by_grid_fallback(raw_bytes, cols, rows)
        used_fallback = True
    return stickers, used_fallback


def parse_grid(text: str) -> Optional[Tuple[int, int]]:
    cleaned = text.strip().lower()
    match = re.match(r"^(\d+)\s*(?:на|x|х|\*|/|:|\s)\s*(\d+)$", cleaned)
    if not match:
        return None
    cols = int(match.group(1))
    rows = int(match.group(2))
    if 1 <= cols <= 20 and 1 <= rows <= 20:
        return cols, rows
    return None


async def safe_send_document(bot: Bot, chat_id: int, data: bytes, filename: str):
    while True:
        try:
            doc = BufferedInputFile(data, filename=filename)
            await bot.send_document(chat_id=chat_id, document=doc)
            await asyncio.sleep(0.35)
            break
        except TelegramRetryAfter as e:
            logger.warning(f"Flood control: ждем {e.retry_after} сек.")
            await asyncio.sleep(e.retry_after + 1)


async def process_zip_background(bot: Bot, chat_id: int, files: List[dict], cols: int, rows: int):
    target_count = cols * rows
    total_archives = len(files)
    status_msg = await bot.send_message(
        chat_id,
        f"⏳ Начинаю умную нарезку ({total_archives} архив(ов), сетка **{cols}×{rows}** = по **{target_count}** объектов с листа)...",
        parse_mode="Markdown",
    )

    temp_in_paths: List[str] = []
    out_paths: List[str] = []

    try:
        processed_sheets = 0
        total_stickers = 0
        fallback_sheets = []
        last_update = time.monotonic()

        part_idx = 1
        fd_out, current_out_path = tempfile.mkstemp(suffix=".zip")
        os.close(fd_out)
        out_paths.append(current_out_path)
        current_part_bytes = 0
        zout = zipfile.ZipFile(current_out_path, "w", compression=zipfile.ZIP_STORED)

        try:
            for arch_num, f_info in enumerate(files, start=1):
                tg_file = await bot.get_file(f_info["file_id"])
                fd_in, temp_in_path = tempfile.mkstemp(suffix=".zip")
                os.close(fd_in)
                temp_in_paths.append(temp_in_path)
                await bot.download_file(tg_file.file_path, destination=temp_in_path)

                with zipfile.ZipFile(temp_in_path, "r") as zin:
                    png_names = sorted(
                        [
                            name
                            for name in zin.namelist()
                            if name.lower().endswith(".png")
                            and not name.startswith("__MACOSX/")
                            and not os.path.basename(name).startswith("._")
                        ]
                    )

                    total_sheets_in_arch = len(png_names)
                    for idx, member_name in enumerate(png_names, start=1):
                        raw_bytes = zin.read(member_name)
                        stickers, used_fb = await asyncio.to_thread(
                            process_single_sheet_sync, raw_bytes, target_count, cols, rows
                        )
                        if used_fb:
                            fallback_sheets.append(os.path.basename(member_name))

                        base_stem = os.path.splitext(os.path.basename(member_name))[0]
                        prefix = f"a{arch_num}_" if total_archives > 1 else ""
                        for s_idx, sticker_bytes in enumerate(stickers, start=1):
                            if current_part_bytes + len(sticker_bytes) > MAX_TG_UPLOAD_BYTES and current_part_bytes > 0:
                                zout.close()
                                part_idx += 1
                                fd_next, next_out_path = tempfile.mkstemp(suffix=".zip")
                                os.close(fd_next)
                                out_paths.append(next_out_path)
                                zout = zipfile.ZipFile(next_out_path, "w", compression=zipfile.ZIP_STORED)
                                current_part_bytes = 0

                            out_filename = f"{prefix}{base_stem}_{s_idx:02d}.png"
                            zout.writestr(out_filename, sticker_bytes)
                            current_part_bytes += len(sticker_bytes) + 128
                            total_stickers += 1

                        processed_sheets += 1
                        del raw_bytes, stickers

                        now = time.monotonic()
                        if now - last_update >= 6.0:
                            last_update = now
                            try:
                                await status_msg.edit_text(
                                    f"⏳ Архив **{arch_num}/{total_archives}** | лист **{idx}/{total_sheets_in_arch}** | готово стикеров: **{total_stickers}**...",
                                    parse_mode="Markdown",
                                )
                            except Exception:
                                pass

                        if idx % 10 == 0:
                            gc.collect()

                # Удаляем скачанный входной том сразу после обработки, чтобы не копить место
                if os.path.exists(temp_in_path):
                    try:
                        os.remove(temp_in_path)
                    except OSError:
                        pass
        finally:
            try:
                zout.close()
            except Exception:
                pass

        if total_stickers == 0:
            await status_msg.edit_text("❌ В архиве не найдено подходящих PNG-файлов.")
            return

        gc.collect()

        report_lines = [
            f"✅ Готово! Обработано листов: **{processed_sheets}**, вырезано стикеров: **{total_stickers}**."
        ]
        if len(out_paths) > 1:
            report_lines.append(
                f"📦 Результат разбит на **{len(out_paths)}** частей (до 48 МБ каждая)."
            )
        if fallback_sheets:
            sample = ", ".join(fallback_sheets[:5])
            extra = f" и еще {len(fallback_sheets) - 5}" if len(fallback_sheets) > 5 else ""
            report_lines.append(
                f"⚠️ На {len(fallback_sheets)} листах объекты соприкасались, применена сетка ({sample}{extra})."
            )
        report_lines.append("📤 Отправляю результат...")
        report = chr(10).join(report_lines)

        await status_msg.edit_text(report, parse_mode="Markdown")

        stem = os.path.splitext(files[0]["file_name"])[0]
        for p_num, path in enumerate(out_paths, start=1):
            if len(out_paths) == 1:
                out_zip_name = f"cut_{cols}x{rows}_{stem}.zip"
            else:
                out_zip_name = f"cut_{cols}x{rows}_{stem}_part{p_num}.zip"
            result_file = FSInputFile(path, filename=out_zip_name)
            await bot.send_document(chat_id=chat_id, document=result_file)
            await asyncio.sleep(0.5)

    except TelegramBadRequest as e:
        if "file is too big" in str(e).lower():
            err_msg = chr(10).join([
                "❌ **Ошибка Telegram Bot API (`file is too big`):**",
                "Telegram запрещает ботам скачивать файлы тяжелее **20 МБ**.",
                "Раздели архив на части **по 15–19 МБ** (по ~60–80 картинок в каждом), отправь их в чат подряд (можно сразу 2–3 архива) и напиши сетку — я склею и нарежу всё за один проход!"
            ])
            await bot.send_message(chat_id, err_msg, parse_mode="Markdown")
        else:
            await bot.send_message(chat_id, f"❌ Ошибка Telegram: `{e}`", parse_mode="Markdown")
    except Exception as e:
        logger.exception("Ошибка при обработке ZIP")
        await bot.send_message(chat_id, f"❌ Ошибка при обработке архива: `{e}`", parse_mode="Markdown")
    finally:
        for path in temp_in_paths + out_paths:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        gc.collect()


dp = Dispatcher()


@dp.message(IsAllowedUser(), Command("start"))
async def cmd_start(message: Message):
    start_text = chr(10).join([
        "👋 **Бот для быстрой умной нарезки стикеров 512×512 готов.**",
        "",
        "1️⃣ **Одиночный PNG:** отправь картинку как файл, затем напиши число предметов (например: `6`). Верну отдельными файлами.",
        "2️⃣ **ZIP-архивы (до 20 МБ каждый):** можешь отправить **сразу несколько** `.zip` подряд в чат, а затем написать сетку (`3 на 2`, `2 на 3`, `6 на 6`) — бот нарежет все архивы пакетно и вернет результат."
    ])
    await message.answer(start_text, parse_mode="Markdown")


@dp.message(IsAllowedUser(), F.document)
async def handle_document(message: Message):
    doc = message.document
    file_name = doc.file_name or "file"
    lower_name = file_name.lower()
    file_size = doc.file_size or 0
    user_id = message.from_user.id

    if lower_name.endswith(".png"):
        user_tasks[user_id] = {
            "mode": "png",
            "file_id": doc.file_id,
            "file_name": file_name,
        }
        await message.answer("🖼 Картинка принята. **Сколько на ней предметов?** (напиши число, например `6`)", parse_mode="Markdown")

    elif lower_name.endswith(".zip"):
        # Мгновенная проверка лимита 20 МБ Telegram Bot API до запуска задачи
        if file_size > MAX_TG_DOWNLOAD_BYTES:
            mb = round(file_size / (1024 * 1024), 1)
            big_warn = chr(10).join([
                f"❌ Архив **{file_name}** весит **{mb} МБ** — Telegram не дает ботам скачивать файлы больше **20 МБ**.",
                "",
                "💡 **Как отправить быстро:**",
                "Раздели его на части **по 15–19 МБ** и отправь **все части подряд** в этот чат. Как только все загрузятся, напиши сетку (например `3 на 2`) — я обработаю все части разом!"
            ])
            await message.answer(big_warn, parse_mode="Markdown")
            return

        # Если пользователь отправляет несколько ZIP подряд — складываем их в одну очередь
        existing = user_tasks.get(user_id)
        if existing and existing.get("mode") == "zip":
            existing["files"].append({"file_id": doc.file_id, "file_name": file_name})
            count_zips = len(existing["files"])
            await message.answer(
                f"📦 Добавлен архив **#{count_zips}** (`{file_name}`). Можешь докинуть еще или сразу написать сетку (например: `3 на 2`).",
                parse_mode="Markdown",
            )
        else:
            user_tasks[user_id] = {
                "mode": "zip",
                "files": [{"file_id": doc.file_id, "file_name": file_name}],
            }
            zip_prompt = chr(10).join([
                "📦 Архив принят. **Какая сетка на листах?**",
                "Напиши, например: `3 на 2`, `2 на 3` или `3 на 3` (или отправь еще архивы следом, если разбил большой файл на части)."
            ])
            await message.answer(zip_prompt, parse_mode="Markdown")
    else:
        await message.answer("⚠️ Отправь **PNG-файл** (без сжатия, как документ) или **ZIP-архив** (до 20 МБ).", parse_mode="Markdown")


@dp.message(IsAllowedUser(), F.photo)
async def handle_photo(message: Message):
    photo_warn = chr(10).join([
        "⚠️ Фото сжато Telegram и потеряло прозрачный фон.",
        "Отправь PNG **как файл (документ)**."
    ])
    await message.answer(photo_warn, parse_mode="Markdown")


@dp.message(IsAllowedUser(), F.text)
async def handle_text(message: Message, bot: Bot):
    user_id = message.from_user.id
    task = user_tasks.get(user_id)

    if not task:
        await message.answer("Сначала отправь PNG-файл или ZIP-архив.")
        return

    text = message.text.strip()

    if task["mode"] == "png":
        if not text.isdigit() or not (1 <= int(text) <= 100):
            await message.answer("⚠️ Введи целое число предметов (от 1 до 100), например: `6`", parse_mode="Markdown")
            return

        count = int(text)
        del user_tasks[user_id]

        wait_msg = await message.answer(f"✂️ Вырезаю **{count}** объектов...", parse_mode="Markdown")

        try:
            tg_file = await bot.get_file(task["file_id"])
            buf = io.BytesIO()
            await bot.download_file(tg_file.file_path, destination=buf)
            raw_bytes = buf.getvalue()

            results = await asyncio.to_thread(extract_objects_by_count, raw_bytes, count)
            del raw_bytes, buf
            gc.collect()

            if not results:
                await wait_msg.edit_text("❌ Не удалось найти объекты на изображении.")
                return

            await wait_msg.edit_text(f"✅ Найдено и вырезано: **{len(results)}**. Отправляю файлы...", parse_mode="Markdown")

            base_stem = os.path.splitext(task["file_name"])[0]
            for idx, png_data in enumerate(results, start=1):
                out_name = f"{base_stem}_{idx:02d}.png"
                await safe_send_document(bot, message.chat.id, png_data, out_name)

            del results
            gc.collect()

        except Exception as e:
            logger.exception("Ошибка обработки PNG")
            await message.answer(f"❌ Ошибка: `{e}`", parse_mode="Markdown")

    elif task["mode"] == "zip":
        grid = parse_grid(text)
        if not grid:
            await message.answer(
                "⚠️ Не понял размер сетки. Напиши в формате `3 на 2` (столбцы на строки), `2 на 3` или `3 на 3`.",
                parse_mode="Markdown",
            )
            return

        cols, rows = grid
        files = task["files"]
        del user_tasks[user_id]

        asyncio.create_task(process_zip_background(bot, message.chat.id, files, cols, rows))


async def health_check(request: web.Request) -> web.Response:
    return web.Response(text="OK", status=200)


async def on_startup(bot: Bot):
    if WEBHOOK_URL:
        full_webhook = f"{WEBHOOK_URL}{WEBHOOK_PATH}"
        await bot.set_webhook(full_webhook, drop_pending_updates=True)
        logger.info(f"Webhook установлен: {full_webhook}")
    else:
        logger.warning("WEBHOOK_URL / RENDER_EXTERNAL_URL не задан!")


def main():
    if not BOT_TOKEN:
        raise RuntimeError("Не задана переменная окружения BOT_TOKEN")

    bot = Bot(token=BOT_TOKEN)
    dp.startup.register(on_startup)

    app = web.Application()
    app.router.add_get("/", health_check)
    app.router.add_get("/health", health_check)

    webhook_requests_handler = SimpleRequestHandler(dispatcher=dp, bot=bot)
    webhook_requests_handler.register(app, path=WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)

    web.run_app(app, host="0.0.0.0", port=PORT)


if __name__ == "__main__":
    main()
