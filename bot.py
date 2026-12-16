import asyncio
import gc
import io
import logging
import os
import re
import tempfile
import zipfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramRetryAfter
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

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

    pil_img = Image.fromarray(cropped, mode="RGBA")
    resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (CANVAS_SIZE, CANVAS_SIZE), (0, 0, 0, 0))
    offset_x = (CANVAS_SIZE - new_w) // 2
    offset_y = (CANVAS_SIZE - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y), resized)

    out_buf = io.BytesIO()
    canvas.save(out_buf, format="PNG", optimize=True)
    return out_buf.getvalue()


def extract_objects_by_count(
    image_bytes: bytes, target_count: int, expected_rows: Optional[int] = None
) -> List[bytes]:
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    rgba = np.array(pil_img)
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
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    rgba = np.array(pil_img)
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
            await asyncio.sleep(0.4)
            break
        except TelegramRetryAfter as e:
            logger.warning(f"Flood control: ждем {e.retry_after} сек.")
            await asyncio.sleep(e.retry_after + 1)


async def process_zip_background(bot: Bot, chat_id: int, file_id: str, orig_name: str, cols: int, rows: int):
    target_count = cols * rows
    status_msg = await bot.send_message(
        chat_id,
        f"⏳ Начинаю умную нарезку архива (**{cols}×{rows}** = по **{target_count}** объектов с листа, без обрезки сдвинутых краев)...",
        parse_mode="Markdown",
    )

    temp_in_path = None
    temp_out_path = None

    try:
        tg_file = await bot.get_file(file_id)
        fd_in, temp_in_path = tempfile.mkstemp(suffix=".zip")
        os.close(fd_in)
        await bot.download_file(tg_file.file_path, destination=temp_in_path)

        fd_out, temp_out_path = tempfile.mkstemp(suffix=".zip")
        os.close(fd_out)

        processed_sheets = 0
        total_stickers = 0
        fallback_sheets = []

        with zipfile.ZipFile(temp_in_path, "r") as zin, zipfile.ZipFile(
            temp_out_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            png_names = sorted(
                [
                    name
                    for name in zin.namelist()
                    if name.lower().endswith(".png")
                    and not name.startswith("__MACOSX/")
                    and not os.path.basename(name).startswith("._")
                ]
            )

            if not png_names:
                await status_msg.edit_text("❌ В архиве не найдено PNG-файлов.")
                return

            for idx, member_name in enumerate(png_names, start=1):
                raw_bytes = zin.read(member_name)
                stickers = extract_objects_by_count(raw_bytes, target_count, expected_rows=rows)

                if len(stickers) < target_count:
                    stickers = slice_image_by_grid_fallback(raw_bytes, cols, rows)
                    fallback_sheets.append(os.path.basename(member_name))

                base_stem = os.path.splitext(os.path.basename(member_name))[0]
                for s_idx, sticker_bytes in enumerate(stickers, start=1):
                    out_filename = f"{base_stem}_{s_idx:02d}.png"
                    zout.writestr(out_filename, sticker_bytes)
                    total_stickers += 1

                processed_sheets += 1
                del raw_bytes, stickers
                if idx % 10 == 0:
                    gc.collect()

        gc.collect()

        report_lines = [
            f"✅ Готово! Обработано листов: **{processed_sheets}**, вырезано стикеров: **{total_stickers}**."
        ]
        if fallback_sheets:
            sample = ", ".join(fallback_sheets[:5])
            extra = f" и еще {len(fallback_sheets) - 5}" if len(fallback_sheets) > 5 else ""
            report_lines.append(
                f"⚠️ На {len(fallback_sheets)} листах объекты соприкасались, применена сетка ({sample}{extra})."
            )
        report_lines.append("📤 Отправляю архив...")
        report = chr(10).join(report_lines)

        await status_msg.edit_text(report, parse_mode="Markdown")

        out_zip_name = f"cut_{cols}x{rows}_{os.path.splitext(orig_name)[0]}.zip"
        result_file = FSInputFile(temp_out_path, filename=out_zip_name)
        await bot.send_document(chat_id=chat_id, document=result_file)

    except Exception as e:
        logger.exception("Ошибка при обработке ZIP")
        await bot.send_message(chat_id, f"❌ Ошибка при обработке архива: `{e}`", parse_mode="Markdown")
    finally:
        for path in (temp_in_path, temp_out_path):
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
        "👋 **Бот для умной нарезки стикеров 512×512 готов.**",
        "",
        "1️⃣ **Одиночный PNG:** отправь картинку как файл, затем напиши число предметов (например: `6`). Верну отдельными файлами.",
        "2️⃣ **ZIP-архив:** отправь `.zip` и сразу следом напиши сетку, например:",
        "• `3 на 2` (3 столбца, 2 строки = 6 объектов)",
        "• `2 на 3` (2 столбца, 3 строки = 6 объектов)",
        "• `3 на 3` (9 объектов)",
        "Бот ищет реальные контуры объектов, поэтому сдвинутые со строгой сетки края **не обрежутся**."
    ])
    await message.answer(start_text, parse_mode="Markdown")


@dp.message(IsAllowedUser(), F.document)
async def handle_document(message: Message):
    doc = message.document
    file_name = doc.file_name or "file"
    lower_name = file_name.lower()
    user_id = message.from_user.id

    if lower_name.endswith(".png"):
        user_tasks[user_id] = {
            "mode": "png",
            "file_id": doc.file_id,
            "file_name": file_name,
        }
        await message.answer("🖼 Картинка принята. **Сколько на ней предметов?** (напиши число, например `6`)", parse_mode="Markdown")

    elif lower_name.endswith(".zip"):
        user_tasks[user_id] = {
            "mode": "zip",
            "file_id": doc.file_id,
            "file_name": file_name,
        }
        zip_prompt = chr(10).join([
            "📦 Архив принят. **Какая сетка на листах?**",
            "Напиши, например: `3 на 2`, `2 на 3` или `3 на 3`"
        ])
        await message.answer(zip_prompt, parse_mode="Markdown")
    else:
        await message.answer("⚠️ Отправь **PNG-файл** (без сжатия, как документ) или **ZIP-архив**.", parse_mode="Markdown")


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
        if not text.isdigit() or not (1 <= int(text) <= 50):
            await message.answer("⚠️ Введи целое число предметов (от 1 до 50), например: `6`", parse_mode="Markdown")
            return

        count = int(text)
        del user_tasks[user_id]

        wait_msg = await message.answer(f"✂️ Вырезаю **{count}** объектов...", parse_mode="Markdown")

        try:
            tg_file = await bot.get_file(task["file_id"])
            buf = io.BytesIO()
            await bot.download_file(tg_file.file_path, destination=buf)
            raw_bytes = buf.getvalue()

            results = extract_objects_by_count(raw_bytes, count)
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
        file_id = task["file_id"]
        file_name = task["file_name"]
        del user_tasks[user_id]

        asyncio.create_task(process_zip_background(bot, message.chat.id, file_id, file_name, cols, rows))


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
