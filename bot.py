import asyncio
import gc
import io
import logging
import os
import re
import tempfile
import time
import uuid
import zipfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.filters import BaseFilter, Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputSticker,
    Message,
)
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
MAX_EMOJI_PER_PACK = 200                  # Лимит Telegram на 1 набор кастомных эмодзи
MAX_STICKER_BYTES = 500 * 1024            # Лимит Telegram на размер 1 статичного PNG-стикера/эмодзи (512 КБ)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Храним текущую задачу пользователя и выбранный режим (zip = вернуть архивами, emoji = собрать пак 512x512)
user_tasks: Dict[int, dict] = {}
user_modes: Dict[int, str] = {}  # user_id -> 'zip' | 'emoji'

# Базовый набор выразительных эмодзи для привязки к кастомным эмодзи
DEFAULT_EMOJIS = [
    "😀", "😃", "😄", "😁", "😆", "😅", "🤣", "😂", "🙂", "🙃",
    "😉", "😊", "😇", "🥰", "😍", "🤩", "😘", "😗", "😚", "😙",
    "😋", "😛", "😜", "🤪", "😝", "🤑", "🤗", "🤭", "🤫", "🤔",
    "🤐", "🤨", "😐", "😑", "😶", "😏", "😒", "🙄", "😬", "🤥",
    "😌", "😔", "😪", "🤤", "😴", "😷", "🤒", "🤕", "🤢", "🤮",
    "🤧", "🥵", "🥶", "🥴", "😵", "🤯", "🤠", "🥳", "😎", "🤓",
    "🧐", "😕", "😟", "🙁", "😮", "😯", "😲", "😳", "🥺", "😦",
    "😧", "😨", "😰", "😥", "😢", "😭", "😱", "😖", "😣", "😞",
    "😓", "😩", "😫", "🥱", "😤", "😡", "😠", "🤬", "😈", "👿",
    "💀", "💩", "🤡", "👹", "👺", "👻", "👽", "👾", "🤖", "😺",
    "😸", "😹", "😻", "😼", "😽", "🙀", "😿", "😾", "❤️", "🧡",
    "💛", "💚", "💙", "💜", "🖤", "🤍", "🤎", "💔", "❣️", "💕",
    "💞", "💓", "💗", "💖", "💘", "💝", "🔥", "✨", "⭐", "🌟",
    "💫", "💥", "💢", "💦", "💨", "🎉", "🎊", "🎈", "🎁", "🏆",
    "👍", "👎", "👏", "🙌", "👐", "🤲", "🤝", "🙏", "✌️", "🤞",
    "🤟", "🤘", "👌", "🤌", "🤏", "👈", "👉", "👆", "👇", "☝️",
    "✋", "🤚", "🖐️", "🖖", "👋", "🤙", "💪", "🦾", "👀", "👁️",
    "🧠", "🫀", "🫁", "🦷", "🦴", "👅", "👄", "💋", "🐶", "🐱",
    "🐭", "🐹", "🐰", "🦊", "🐻", "🐼", "🐨", "🐯", "🦁", "🐮",
    "🐷", "🐸", "🐵", "🐔", "🐧", "🐦", "🐤", "🦆", "🦅", "🦉",
]


def natural_sort_key(s: str):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)]


class IsAllowedUser(BaseFilter):
    async def __call__(self, message: Message) -> bool:
        return message.from_user is not None and message.from_user.id in ALLOWED_USERS


class IsAllowedCallback(BaseFilter):
    async def __call__(self, callback: CallbackQuery) -> bool:
        return callback.from_user is not None and callback.from_user.id in ALLOWED_USERS


def get_mode_keyboard(current_mode: str) -> InlineKeyboardMarkup:
    zip_label = "✅ Режим: Нарезка в ZIP" if current_mode == "zip" else "📦 Режим: Нарезка в ZIP"
    emoji_label = "✅ Режим: Пак эмодзи 512×512 (до 200 шт)" if current_mode == "emoji" else "🎨 Режим: Пак эмодзи 512×512 (до 200 шт)"
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=zip_label, callback_data="set_mode:zip")],
            [InlineKeyboardButton(text=emoji_label, callback_data="set_mode:emoji")],
        ]
    )


def trim_and_fit_512(rgba_array: np.ndarray, enforce_limit_512kb: bool = False) -> Optional[bytes]:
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

    bgra_canvas = cv2.cvtColor(canvas, cv2.COLOR_RGBA2BGRA)
    ok, encoded = cv2.imencode(
        ".png",
        bgra_canvas,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not ok:
        return None

    data = encoded.tobytes()
    # Если файл собирается для загрузки в пак Telegram и вдруг тяжелее 500 КБ — повышаем уровень сжатия PNG без потери цвета
    if enforce_limit_512kb and len(data) > MAX_STICKER_BYTES:
        ok9, encoded9 = cv2.imencode(
            ".png",
            bgra_canvas,
            [cv2.IMWRITE_PNG_COMPRESSION, 9],
        )
        if ok9:
            data = encoded9.tobytes()
    return data


def extract_objects_by_count(
    image_bytes: bytes,
    target_count: int,
    expected_rows: Optional[int] = None,
    enforce_limit_512kb: bool = False,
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

        png_bytes = trim_and_fit_512(obj_rgba, enforce_limit_512kb=enforce_limit_512kb)
        if png_bytes:
            results.append(png_bytes)

    return results


def slice_image_by_grid_fallback(
    image_bytes: bytes, cols: int, rows: int, enforce_limit_512kb: bool = False
) -> List[bytes]:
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
            png_bytes = trim_and_fit_512(cell, enforce_limit_512kb=enforce_limit_512kb)
            if png_bytes:
                results.append(png_bytes)

    return results


def process_single_sheet_sync(
    raw_bytes: bytes, target_count: int, cols: int, rows: int, enforce_limit_512kb: bool = False
) -> Tuple[List[bytes], bool]:
    stickers = extract_objects_by_count(
        raw_bytes, target_count, expected_rows=rows, enforce_limit_512kb=enforce_limit_512kb
    )
    used_fallback = False
    if len(stickers) < target_count:
        stickers = slice_image_by_grid_fallback(
            raw_bytes, cols, rows, enforce_limit_512kb=enforce_limit_512kb
        )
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


def make_pack_short_name(bot_username: str, pack_index: int) -> str:
    uid = uuid.uuid4().hex[:10]
    return f"e{pack_index}_{uid}_by_{bot_username}"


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


async def safe_upload_sticker_file(bot: Bot, user_id: int, png_bytes: bytes, filename: str) -> str:
    while True:
        try:
            inp = BufferedInputFile(png_bytes, filename=filename)
            uploaded = await bot.upload_sticker_file(user_id=user_id, sticker=inp, sticker_format="static")
            return uploaded.file_id
        except TelegramRetryAfter as e:
            logger.warning(f"Flood control upload_sticker_file: ждем {e.retry_after} сек.")
            await asyncio.sleep(e.retry_after + 1)


async def safe_create_emoji_set(
    bot: Bot, user_id: int, name: str, title: str, first_file_id: str, first_emoji: str
):
    sticker_item = InputSticker(
        sticker=first_file_id,
        format="static",
        emoji_list=[first_emoji],
    )
    while True:
        try:
            await bot.create_new_sticker_set(
                user_id=user_id,
                name=name,
                title=title,
                stickers=[sticker_item],
                sticker_type="custom_emoji",
            )
            break
        except TelegramRetryAfter as e:
            logger.warning(f"Flood control create_new_sticker_set: ждем {e.retry_after} сек.")
            await asyncio.sleep(e.retry_after + 1)


async def safe_add_emoji_to_set(bot: Bot, user_id: int, name: str, file_id: str, emoji_char: str):
    sticker_item = InputSticker(
        sticker=file_id,
        format="static",
        emoji_list=[emoji_char],
    )
    while True:
        try:
            await bot.add_sticker_to_set(
                user_id=user_id,
                name=name,
                sticker=sticker_item,
            )
            break
        except TelegramRetryAfter as e:
            logger.warning(f"Flood control add_sticker_to_set: ждем {e.retry_after} сек.")
            await asyncio.sleep(e.retry_after + 1)


async def process_emoji_pack_background(
    bot: Bot, chat_id: int, user_id: int, files: List[dict], cols: int, rows: int, base_title: str
):
    target_count = cols * rows
    total_archives = len(files)
    status_msg = await bot.send_message(
        chat_id,
        f"🎨 Начинаю сборку пака(ов) эмодзи **512×512** (по 200 шт в паке) из {total_archives} архив(ов), сетка **{cols}×{rows}**...",
        parse_mode="Markdown",
    )

    temp_in_paths: List[str] = []
    created_links: List[str] = []
    fallback_sheets: List[str] = []

    try:
        me = await bot.get_me()
        bot_username = me.username

        processed_sheets = 0
        total_added = 0
        pack_num = 0
        count_in_current_pack = 0
        current_pack_name = ""
        last_update = time.monotonic()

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
                    ],
                    key=natural_sort_key,
                )

                total_sheets_in_arch = len(png_names)
                for idx, member_name in enumerate(png_names, start=1):
                    raw_bytes = zin.read(member_name)
                    stickers, used_fb = await asyncio.to_thread(
                        process_single_sheet_sync, raw_bytes, target_count, cols, rows, True
                    )
                    if used_fb:
                        fallback_sheets.append(os.path.basename(member_name))

                    for s_idx, sticker_bytes in enumerate(stickers, start=1):
                        emoji_char = DEFAULT_EMOJIS[total_added % len(DEFAULT_EMOJIS)]
                        file_id = await safe_upload_sticker_file(bot, user_id, sticker_bytes, f"e_{total_added + 1}.png")

                        # Если пак еще не создан или в текущем уже 200 эмодзи — создаем новый пак
                        if pack_num == 0 or count_in_current_pack >= MAX_EMOJI_PER_PACK:
                            pack_num += 1
                            count_in_current_pack = 0
                            current_pack_name = make_pack_short_name(bot_username, pack_num)
                            pack_title = base_title if pack_num == 1 else f"{base_title} #{pack_num}"
                            pack_title = pack_title[:64]
                            await safe_create_emoji_set(
                                bot, user_id, current_pack_name, pack_title, file_id, emoji_char
                            )
                            created_links.append(f"https://t.me/addemoji/{current_pack_name}")
                            count_in_current_pack = 1
                        else:
                            await safe_add_emoji_to_set(
                                bot, user_id, current_pack_name, file_id, emoji_char
                            )
                            count_in_current_pack += 1

                        total_added += 1
                        # Небольшая пауза между запросами к Telegram API, чтобы не ловить Flood Control
                        await asyncio.sleep(0.25)

                    processed_sheets += 1
                    del raw_bytes, stickers

                    now = time.monotonic()
                    if now - last_update >= 6.0:
                        last_update = now
                        try:
                            await status_msg.edit_text(
                                f"🎨 Архив **{arch_num}/{total_archives}** | лист **{idx}/{total_sheets_in_arch}** | загружено эмодзи: **{total_added}** (паков: **{pack_num}**)...",
                                parse_mode="Markdown",
                            )
                        except Exception:
                            pass

                    if idx % 10 == 0:
                        gc.collect()

            if os.path.exists(temp_in_path):
                try:
                    os.remove(temp_in_path)
                except OSError:
                    pass

        if total_added == 0:
            await status_msg.edit_text("❌ В архиве не найдено подходящих PNG-файлов.")
            return

        gc.collect()

        report_lines = [
            f"✅ **Готово!** Создано паков эмодзи (512×512): **{len(created_links)}**.",
            f"📊 Листов обработано: **{processed_sheets}**, загружено эмодзи: **{total_added}**.",
            "",
            "🔗 **Ссылки на ваши наборы:**",
        ]
        for p_idx, link in enumerate(created_links, start=1):
            report_lines.append(f"{p_idx}. {link}")

        if fallback_sheets:
            sample = ", ".join(fallback_sheets[:5])
            extra = f" и еще {len(fallback_sheets) - 5}" if len(fallback_sheets) > 5 else ""
            report_lines.append(
                f"\n⚠️ На {len(fallback_sheets)} листах объекты соприкасались, применена сетка ({sample}{extra})."
            )

        await status_msg.edit_text(chr(10).join(report_lines), parse_mode="Markdown")

    except TelegramBadRequest as e:
        if "file is too big" in str(e).lower():
            await bot.send_message(chat_id, "❌ Ошибка: один из входных ZIP тяжелее 20 МБ (лимит Telegram Bot API).", parse_mode="Markdown")
        else:
            await bot.send_message(chat_id, f"❌ Ошибка Telegram при сборке пака: `{e}`", parse_mode="Markdown")
    except Exception as e:
        logger.exception("Ошибка при сборке пака эмодзи")
        await bot.send_message(chat_id, f"❌ Ошибка при сборке пака: `{e}`", parse_mode="Markdown")
    finally:
        for path in temp_in_paths:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        gc.collect()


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
                        ],
                        key=natural_sort_key,
                    )

                    total_sheets_in_arch = len(png_names)
                    for idx, member_name in enumerate(png_names, start=1):
                        raw_bytes = zin.read(member_name)
                        stickers, used_fb = await asyncio.to_thread(
                            process_single_sheet_sync, raw_bytes, target_count, cols, rows, False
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
            f"✅ Готово! Обработано листов: **{processed_sheets}**, вырезано стикеров: **{total_stickers}**."        ]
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
                "Раздели архив на части **по 15–19 МБ**, отправь их в чат подряд и напиши сетку — я нарежу всё за один проход!"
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
    user_id = message.from_user.id
    mode = user_modes.get(user_id, "zip")
    start_text = chr(10).join([
        "👋 **Бот для нарезки стикеров и сборки паков эмодзи 512×512 готов.**",
        "",
        "1️⃣ **Одиночный PNG:** отправь картинку как файл → напиши число предметов (например: `6`) → верну отдельными файлами.",
        "2️⃣ **ZIP-архивы (до 20 МБ каждый):** кидай один или несколько `.zip` подряд в чат, затем укажи сетку (`3 на 2`, `2 на 3`, `6 на 6`).",
        "",
        "👇 **Выбери, что делать с ZIP-архивами:**",
        "• **Нарезка в ZIP** — вернет нарезанные PNG 512×512 архивами.",
        "• **Пак эмодзи 512×512** — сам создаст наборы кастомных эмодзи в Telegram (до 200 шт в паке) и пришлет ссылки!"
    ])
    await message.answer(start_text, parse_mode="Markdown", reply_markup=get_mode_keyboard(mode))


@dp.callback_query(IsAllowedCallback(), F.data.startswith("set_mode:"))
async def cb_set_mode(callback: CallbackQuery):
    user_id = callback.from_user.id
    new_mode = callback.data.split(":", 1)[1]
    user_modes[user_id] = new_mode
    try:
        await callback.message.edit_reply_markup(reply_markup=get_mode_keyboard(new_mode))
    except Exception:
        pass
    if new_mode == "emoji":
        await callback.answer("Выбран режим: Авто-создание пака эмодзи 512×512 (по 200 шт)")
    else:
        await callback.answer("Выбран режим: Нарезка в ZIP-архивы")


@dp.message(IsAllowedUser(), F.document)
async def handle_document(message: Message):
    doc = message.document
    file_name = doc.file_name or "file"
    lower_name = file_name.lower()
    file_size = doc.file_size or 0
    user_id = message.from_user.id
    current_mode = user_modes.get(user_id, "zip")

    if lower_name.endswith(".png"):
        user_tasks[user_id] = {
            "mode": "png",
            "file_id": doc.file_id,
            "file_name": file_name,
        }
        await message.answer("🖼 Картинка принята. **Сколько на ней предметов?** (напиши число, например `6`)", parse_mode="Markdown")

    elif lower_name.endswith(".zip"):
        if file_size > MAX_TG_DOWNLOAD_BYTES:
            mb = round(file_size / (1024 * 1024), 1)
            big_warn = chr(10).join([
                f"❌ Архив **{file_name}** весит **{mb} МБ** — Telegram не дает ботам скачивать файлы больше **20 МБ**.",
                "",
                "💡 **Как отправить быстро:**",
                "Раздели его на части **по 15–19 МБ** и отправь **все части подряд** в этот чат. Как только все загрузятся, напиши сетку (например `3 на 2`)!"
            ])
            await message.answer(big_warn, parse_mode="Markdown")
            return

        existing = user_tasks.get(user_id)
        if existing and existing.get("mode") == "zip" and existing.get("step") == "await_grid":
            existing["files"].append({"file_id": doc.file_id, "file_name": file_name})
            count_zips = len(existing["files"])
            await message.answer(
                f"📦 Добавлен архив **#{count_zips}** (`{file_name}`). Можешь докинуть еще или сразу написать сетку (например: `3 на 2`).",
                parse_mode="Markdown",
            )
        else:
            user_tasks[user_id] = {
                "mode": "zip",
                "step": "await_grid",
                "files": [{"file_id": doc.file_id, "file_name": file_name}],
            }
            action_hint = "создам паки эмодзи 512×512 (по 200 шт)" if current_mode == "emoji" else "нарежу в ZIP"
            zip_prompt = chr(10).join([
                f"📦 Архив принят (режим: **{action_hint}**).",
                "**Какая сетка на листах?** Напиши, например: `3 на 2`, `2 на 3` или `3 на 3` (или докинь еще `.zip` следом)."
            ])
            await message.answer(zip_prompt, parse_mode="Markdown", reply_markup=get_mode_keyboard(current_mode))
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
    current_mode = user_modes.get(user_id, "zip")

    if not task:
        await message.answer("Сначала отправь PNG-файл или ZIP-архив.", reply_markup=get_mode_keyboard(current_mode))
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

            results = await asyncio.to_thread(extract_objects_by_count, raw_bytes, count, None, False)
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
        step = task.get("step", "await_grid")

        if step == "await_grid":
            grid = parse_grid(text)
            if not grid:
                await message.answer(
                    "⚠️ Не понял размер сетки. Напиши в формате `3 на 2` (столбцы на строки), `2 на 3` или `3 на 3`.",
                    parse_mode="Markdown",
                )
                return

            cols, rows = grid
            files = task["files"]

            # Если выбран режим создания пака эмодзи — спрашиваем название пака
            if current_mode == "emoji":
                task["step"] = "await_title"
                task["cols"] = cols
                task["rows"] = rows
                await message.answer(
                    "✏️ **Напиши название для пака эмодзи** (до 64 символов, например: `Милые котики`).\nЕсли будет больше 200 эмодзи, бот сам создаст `Название #2`, `Название #3` и т.д.",
                    parse_mode="Markdown",
                )
                return

            # Иначе — стандартная быстрая нарезка в ZIP без сжатия
            del user_tasks[user_id]
            asyncio.create_task(process_zip_background(bot, message.chat.id, files, cols, rows))

        elif step == "await_title":
            pack_title = text[:64]
            files = task["files"]
            cols = task["cols"]
            rows = task["rows"]
            del user_tasks[user_id]

            asyncio.create_task(
                process_emoji_pack_background(bot, message.chat.id, user_id, files, cols, rows, pack_title)
            )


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
