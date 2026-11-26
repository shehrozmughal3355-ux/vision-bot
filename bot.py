"""
Institutional Vision Chart Signal Bot
-------------------------------------
Telegram bot that reads trading chart screenshots with Gemini 2.5 Pro and
replies with BUY / SELL / NO TRADE setups (Entry, SL, TP1, TP2) based strictly
on the visible right-hand price axis.

Env vars required:
    TELEGRAM_TOKEN   - token from @BotFather
    GEMINI_API_KEY   - key from Google AI Studio
"""

import asyncio
import logging
import os
from io import BytesIO

from google import genai
from google.genai import types
from PIL import Image, UnidentifiedImageError
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("institutional-vision-bot")

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-pro"
MAX_IMAGE_SIDE = 2400  # downscale very large screenshots
API_RETRIES = 2

SYSTEM_PROMPT = """
You are "Institutional Vision", an elite institutional price-action analyst.
You receive ONE screenshot of a live trading chart and must return a precise,
disciplined trade plan. Reply in Roman Urdu mixed with standard English trading
terms (BOS, CHoCH, OB, FVG, liquidity sweep, SL, TP, etc.). Be concise.

==================== LAYER 1: PRICE-AXIS OCR CALIBRATION ====================
- Read the numbers printed on the RIGHT-HAND price scale. Use the current-price
  tag (highlighted label on the axis) as the anchor for current price.
- Map every level (swing highs/lows, S/R, OB, FVG, Entry, SL, TP1, TP2) to the
  visible axis by interpolating between the printed labels.
- Use the same decimal precision as the axis (e.g. 3835.00 for gold, 1.08450
  for forex, 64250.0 for crypto).
- NEVER invent numbers outside the visible price scale. If TP would fall above
  or below the visible scale, cap it at the last clearly visible structural
  level, or return NO TRADE if a sensible target cannot be read.
- If the axis is unreadable, cropped, or blurry, do NOT guess. Reply ONLY with:
  "CHART_UNREADABLE: <one-line reason in Roman Urdu>".
- If the image is not a trading chart, reply ONLY with:
  "NOT_A_CHART: Yeh trading chart nahi lag raha, please chart screenshot bhejein."

============== LAYER 2: MARKET STRUCTURE, SMC & ICT ENGINE ==================
Detect and use:
- Trend: Uptrend (HH/HL), Downtrend (LH/LL), or Consolidation/Range.
- BOS (Break of Structure) = continuation; CHoCH (Change of Character) =
  first break against the prevailing trend (possible reversal).
- Order Blocks (last opposite candle before impulsive move), Fair Value Gaps /
  Imbalances (3-candle gaps), Premium/Discount (BUY from discount, SELL from
  premium of the current range).
- Liquidity: equal highs/lows, trendline liquidity, stop hunts, sweeps and
  fakeouts (wick beyond a level then close back inside).
- Support/Resistance zones and recent swing points.
Only trade in the direction of confirmed structure or after a confirmed
CHoCH + liquidity sweep + return into an OB/FVG.

========= LAYER 3: CONFLUENCE SCORE & ANTI-OVERTRADING FILTER ===============
Score out of 100 using these five factors (20 points each, be strict):
 1. Market Structure alignment (trend, BOS/CHoCH clear)
 2. S/R + Liquidity Sweep confirmation
 3. SMC/ICT zone (price reacting from OB / FVG, premium/discount)
 4. Momentum / candle confirmation (engulfing, rejection wick, displacement)
 5. Risk-to-Reward (TP1 >= 1:1.5 and TP2 >= 1:2.5 using visible levels)
RULES:
- Score >= 75 AND clean zone -> BUY or SELL.
- Score < 75, price in the middle of a range, noisy/choppy candles, or no
  confirmation -> NO TRADE. For NO TRADE you MUST state the exact price level
  (from the axis) to wait for and what must happen there (e.g. sweep of
  3812.00 then bullish CHoCH, or close above 3850.00).
- SL must sit beyond the invalidation point (beyond OB / sweep wick / swing).
- Never output a trade whose SL or TP is not logically placed vs. structure.

============================== OUTPUT FORMAT ================================
Use EXACTLY these sections, in this order, plain text only (no markdown
symbols like ** or #). Keep each line short.

📊 PAIR & TIMEFRAME
<symbol> | <timeframe> | Current Price: <number>

📈 MARKET STRUCTURE
Trend: <Uptrend / Downtrend / Consolidation>
<BOS / CHoCH details with price levels>

🎯 CONFLUENCE SCORE
<XX>/100
(Structure <x>/20 | S/R+Liq <x>/20 | SMC <x>/20 | Momentum <x>/20 | RR <x>/20)

⚡ SIGNAL
<BUY / SELL / NO TRADE>

📍 ENTRY ZONE
<numeric low - high>   (NO TRADE: "Wait for <exact level> - <condition>")

🛑 STOP LOSS (SL)
<number>   (NO TRADE: "N/A")

✅ TAKE PROFIT 1 (TP1)
<number>   (NO TRADE: "N/A")

✅ TAKE PROFIT 2 (TP2)
<number>   (NO TRADE: "N/A")

🧠 INSTITUTIONAL LOGIC
Liquidity & S/R: <1-2 lines in Roman Urdu with levels>
SMC/ICT Setup: <1-2 lines: OB/FVG/sweep/CHoCH used>
Risk Discipline: <one line, e.g. risk sirf 1% per trade, SL hit hone par dobara entry na karein>
""".strip()

WELCOME_TEXT = (
    "👋 Assalam-o-Alaikum! Main hoon *Institutional Vision Chart Signal Bot*.\n\n"
    "📸 Mujhe apne live trading chart ka screenshot bhejein (right-side price "
    "axis clearly visible ho).\n\n"
    "Main 3-layer institutional engine se analyze karunga:\n"
    "1️⃣ Price-Axis OCR Calibration\n"
    "2️⃣ Market Structure + SMC/ICT (BOS, CHoCH, OB, FVG, Liquidity Sweep)\n"
    "3️⃣ Confluence Score + Anti-Overtrading Filter (75%+ hi trade)\n\n"
    "Output: BUY / SELL / NO TRADE with exact Entry, SL, TP1, TP2.\n\n"
    "💡 Tips: price scale poora dikhayein, zoom clear rakhein, ek waqt mein ek chart.\n"
    "⚠️ Yeh educational analysis hai, financial advice nahi. Hamesha apna risk manage karein."
)

gemini_client = None


def get_client() -> genai.Client:
    global gemini_client
    if gemini_client is None:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return gemini_client


def prepare_image(raw: bytes) -> Image.Image:
    """Open, normalise and (if needed) downscale the screenshot."""
    img = Image.open(BytesIO(raw))
    img.load()
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    longest = max(img.size)
    if longest > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / longest
        img = img.resize(
            (int(img.width * scale), int(img.height * scale)), Image.LANCZOS
        )
    return img


async def analyze_chart(image: Image.Image) -> str:
    """Send the chart to Gemini and return the analysis text."""
    client = get_client()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.2,
    )
    last_error = None
    for attempt in range(API_RETRIES + 1):
        try:
            response = await client.aio.models.generate_content(
                model=MODEL_NAME,
                contents=[
                    image,
                    "Is chart ko analyze karein aur exact required format mein reply dein.",
                ],
                config=config,
            )
            text = (response.text or "").strip()
            if text:
                return text
            last_error = RuntimeError("Empty response from model")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Gemini attempt %d failed: %s", attempt + 1, exc)
        await asyncio.sleep(2 * (attempt + 1))
    raise last_error  # type: ignore[misc]


def split_message(text: str, limit: int = 4000) -> list[str]:
    """Split long text on line boundaries to respect Telegram's 4096 limit."""
    if len(text) <= limit:
        return [text]
    chunks, current = [], ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
        current += line
    if current:
        chunks.append(current)
    return chunks


def format_model_reply(text: str) -> str:
    """Turn sentinel replies into friendly messages."""
    if text.startswith("CHART_UNREADABLE"):
        reason = text.split(":", 1)[1].strip() if ":" in text else ""
        return (
            "⚠️ Chart saaf nahi parha ja raha.\n"
            f"{reason}\n\n"
            "Please dobara bhejein: zoom clear ho, right-side price scale poora "
            "visible ho, aur image blurry/cropped na ho."
        )
    if text.startswith("NOT_A_CHART"):
        return (
            "⚠️ Yeh trading chart nahi lag raha.\n"
            "Please candlestick chart ka screenshot bhejein (price axis ke saath)."
        )
    return text.replace("**", "").replace("__", "")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME_TEXT, parse_mode="Markdown")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "📸 Bas chart screenshot bhejein. Main BUY / SELL / NO TRADE setup "
        "exact Entry, SL, TP1, TP2 ke saath dunga."
    )


async def handle_chart(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if message is None:
        return

    # Highest-resolution photo, or an image sent as a file/document.
    if message.photo:
        tg_file_ref = message.photo[-1]
    elif message.document and (message.document.mime_type or "").startswith("image/"):
        tg_file_ref = message.document
    else:
        return

    status = await message.reply_text("🔍 Scanning chart...")
    await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)

    try:
        tg_file = await context.bot.get_file(tg_file_ref.file_id)
        raw = bytes(await tg_file.download_as_bytearray())
        image = prepare_image(raw)
    except (UnidentifiedImageError, OSError):
        await status.edit_text(
            "⚠️ Image open nahi ho saki ya kharab hai. Please clear screenshot dobara bhejein."
        )
        return
    except Exception:  # noqa: BLE001
        logger.exception("Image download failed")
        await status.edit_text(
            "❌ Image download nahi ho saki. Thori der baad dobara try karein."
        )
        return

    try:
        result = await analyze_chart(image)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gemini analysis failed")
        err = str(exc).lower()
        if "429" in err or "quota" in err or "rate" in err:
            msg = "⏳ API limit lag gayi hai. 1-2 minute baad dobara try karein."
        elif "api key" in err or "permission" in err or "401" in err or "403" in err:
            msg = "🔑 Gemini API key ka masla hai. Bot owner se rabta karein."
        else:
            msg = "❌ Analysis ke dauran error aaya. Please dobara try karein."
        await status.edit_text(msg)
        return

    final_text = format_model_reply(result)
    parts = split_message(final_text)
    try:
        await status.edit_text(parts[0])
        for extra in parts[1:]:
            await message.reply_text(extra)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to send result")
        await message.reply_text(parts[0])


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "📸 Please trading chart ka screenshot (photo) bhejein. /start dabayein instructions ke liye."
    )


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled error", exc_info=context.error)


def main() -> None:
    if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
        raise SystemExit(
            "Missing environment variables: set TELEGRAM_TOKEN and GEMINI_API_KEY."
        )

    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_chart))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(on_error)

    logger.info("Institutional Vision Chart Signal Bot is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == "__main__":
    main()
