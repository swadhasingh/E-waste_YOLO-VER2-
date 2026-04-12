"""
E-Waste Urban Miner — v3.1
YOLOv8 + EfficientNet + Security (7 Layers) + ETL Integration

SECURITY LAYERS IMPLEMENTED:
  Layer 1 — API Key Authentication     (X-API-Key header)
  Layer 2 — Rate Limiting              (slowapi, 30 req/min per IP)
  Layer 3 — Input Validation           (file type, size, dimensions)
  Layer 4 — CORS Restriction           (configurable allowed origins)
  Layer 5 — Security Headers           (HSTS, XSS, CSP, etc.)
  Layer 6 — Secret Management          (.env, never hardcoded)
  Layer 7 — Request Audit Logging      (SQLite, all requests logged)
"""

from fastapi import (
    FastAPI, File, UploadFile, HTTPException,
    Query, Request, Depends, Security
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security.api_key import APIKeyHeader
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError
import io, os, re, cv2, base64, numpy as np
import sqlite3, time, logging
from typing import List, Optional
from datetime import datetime
from dotenv import load_dotenv
from collections import defaultdict
from pathlib import Path

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from ultralytics import YOLO
from langchain_groq import ChatGroq
# SerpAPIWrapper removed — using direct HTTP copper price fetch
from pydantic import BaseModel, Field

load_dotenv()

# ── LOGGING ───────────────────────────────────────────────────────────────────

Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/app.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("ewaste")

# ══════════════════════════════════════════════════════════════════════════════
# SECURITY LAYER 7 — AUDIT DATABASE
# ══════════════════════════════════════════════════════════════════════════════

AUDIT_DB = Path("logs/audit.db")

def init_audit_db():
    conn = sqlite3.connect(AUDIT_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS request_log (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    TEXT NOT NULL,
            ip           TEXT,
            method       TEXT,
            endpoint     TEXT,
            status_code  INTEGER,
            user_agent   TEXT,
            file_size    INTEGER,
            duration_ms  REAL,
            blocked      INTEGER DEFAULT 0,
            block_reason TEXT
        )
    """)
    conn.commit()
    conn.close()

init_audit_db()

def audit_log(ip, method, endpoint, status, user_agent="",
              file_size=0, duration_ms=0.0, blocked=False, block_reason=""):
    try:
        conn = sqlite3.connect(AUDIT_DB)
        conn.execute("""
            INSERT INTO request_log
            (timestamp, ip, method, endpoint, status_code, user_agent,
             file_size, duration_ms, blocked, block_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (datetime.now().isoformat(), ip, method, endpoint, status,
              user_agent, file_size, duration_ms, int(blocked), block_reason))
        conn.commit()
        conn.close()
    except Exception as e:
        log.warning(f"Audit log failed: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# SECURITY LAYER 2 — RATE LIMITING
# ══════════════════════════════════════════════════════════════════════════════

RATE_LIMIT = os.getenv("RATE_LIMIT_PER_MINUTE", "30")
limiter    = Limiter(key_func=get_remote_address)

# ── APP INIT ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="E-Waste Urban Miner",
    description="YOLOv8 e-waste detection with 7-layer security",
    version="3.1.0"
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ══════════════════════════════════════════════════════════════════════════════
# SECURITY LAYER 4 — CORS RESTRICTION
# ══════════════════════════════════════════════════════════════════════════════

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# ══════════════════════════════════════════════════════════════════════════════
# SECURITY LAYER 5 — SECURITY HEADERS MIDDLEWARE
# ══════════════════════════════════════════════════════════════════════════════

@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    start_time = time.time()
    response   = await call_next(request)
    duration   = (time.time() - start_time) * 1000

    response.headers["X-Content-Type-Options"]  = "nosniff"
    response.headers["X-Frame-Options"]         = "DENY"
    response.headers["X-XSS-Protection"]        = "1; mode=block"
    response.headers["Referrer-Policy"]         = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://fonts.gstatic.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: blob:; "
        "connect-src 'self';"
    )
    response.headers["Permissions-Policy"]      = "camera=(), microphone=(), geolocation=()"
    response.headers["X-Request-Duration-Ms"]   = f"{duration:.2f}"

    ip         = request.client.host if request.client else "unknown"
    user_agent = request.headers.get("user-agent", "")
    audit_log(ip, request.method, str(request.url.path),
              response.status_code, user_agent, duration_ms=duration)
    return response

# ══════════════════════════════════════════════════════════════════════════════
# SECURITY LAYER 6 — SECRET MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "")
SERPAPI_API_KEY     = os.getenv("SERPAPI_API_KEY", "")
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
API_SECRET_KEY      = os.getenv("API_SECRET_KEY", "dev-key-change-in-production")

if GROQ_API_KEY:    os.environ["GROQ_API_KEY"]    = GROQ_API_KEY
if SERPAPI_API_KEY: os.environ["SERPAPI_API_KEY"] = SERPAPI_API_KEY

if API_SECRET_KEY == "dev-key-change-in-production":
    log.warning("⚠️  Using default API_SECRET_KEY — set in .env for production")

# ══════════════════════════════════════════════════════════════════════════════
# SECURITY LAYER 1 — API KEY AUTHENTICATION
# ══════════════════════════════════════════════════════════════════════════════

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

PUBLIC_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json",
                "/favicon.ico", "/categories"}

async def verify_api_key(
    request: Request,
    api_key: Optional[str] = Security(api_key_header)
):
    if request.url.path in PUBLIC_PATHS or request.url.path.startswith("/static"):
        return True
    if not api_key:
        ip = request.client.host if request.client else "unknown"
        audit_log(ip, request.method, request.url.path, 401,
                  blocked=True, block_reason="Missing API key")
        raise HTTPException(
            status_code=401,
            detail="API key required. Add X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"}
        )
    if api_key != API_SECRET_KEY:
        ip = request.client.host if request.client else "unknown"
        audit_log(ip, request.method, request.url.path, 403,
                  blocked=True, block_reason="Invalid API key")
        raise HTTPException(status_code=403, detail="Invalid API key.")
    return True

# ══════════════════════════════════════════════════════════════════════════════
# SECURITY LAYER 3 — INPUT VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

ALLOWED_MIME  = {"image/jpeg", "image/png", "image/webp", "image/jpg"}
MAX_SIZE_MB   = 15
MAX_DIM       = 4096
MIN_DIM       = 32

async def validate_image(file: UploadFile) -> bytes:
    content_type = file.content_type or ""
    ext = (file.filename or "").lower().split(".")[-1]
    if content_type not in ALLOWED_MIME and ext not in ("jpg","jpeg","png","webp"):
        raise HTTPException(status_code=415,
            detail=f"Unsupported type '{content_type}'. Upload JPG, PNG or WEBP.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(contents) / 1024 / 1024 > MAX_SIZE_MB:
        raise HTTPException(status_code=413,
            detail=f"File too large. Max {MAX_SIZE_MB}MB.")

    try:
        img = Image.open(io.BytesIO(contents))
        img.verify()
        img = Image.open(io.BytesIO(contents))
        w, h = img.size
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or corrupt image.")

    if w < MIN_DIM or h < MIN_DIM:
        raise HTTPException(status_code=400,
            detail=f"Image too small ({w}×{h}). Min {MIN_DIM}px.")
    if w > MAX_DIM or h > MAX_DIM:
        raise HTTPException(status_code=400,
            detail=f"Image too large ({w}×{h}). Max {MAX_DIM}px.")

    log.info(f"  ✅ Validated: {file.filename} ({w}×{h})")
    return contents

# ── STATIC FILES ──────────────────────────────────────────────────────────────

if os.path.exists("static/_next"):
    app.mount("/_next", StaticFiles(directory="static/_next"), name="next")
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ── E-WASTE DATABASE ──────────────────────────────────────────────────────────

# ── REALISTIC E-WASTE DATABASE ───────────────────────────────────────────────
# Values based on UNEP/StEP reports and Indian scrap market averages.
# These represent MEDIUM-sized consumer-grade devices (the baseline).
# Size multipliers (below) scale these up/down based on detected bbox area.
EWASTE_DATABASE = {
    "Battery": {
        # Standard Li-ion phone/laptop battery ~150g
        "Copper_g":5.0,"Gold_g":0.0,"Silver_g":0.003,"Platinum_g":0.0,"Palladium_g":0.0,
        "Neodymium_g":0.0,"Indium_g":0.0,"Cobalt_g":4.0,"Lithium_g":3.0,"Manganese_g":3.5,
        "Hazardous":"Lithium, Cobalt, Cadmium","CO2_savings_kg":5.0
    },
    "Keyboard": {
        # Standard desktop keyboard ~900g
        "Copper_g":10.0,"Gold_g":0.0008,"Silver_g":0.008,"Platinum_g":0.0,"Palladium_g":0.0003,
        "Neodymium_g":0.0,"Indium_g":0.0,"Cobalt_g":0.0,"Lithium_g":0.0,"Manganese_g":0.0,
        "Hazardous":"PVC, Brominated flame retardants","CO2_savings_kg":1.8
    },
    "Microwave": {
        # Standard 20L countertop microwave ~12kg
        "Copper_g":500.0,"Gold_g":0.008,"Silver_g":0.06,"Platinum_g":0.0005,"Palladium_g":0.001,
        "Neodymium_g":0.3,"Indium_g":0.0,"Cobalt_g":0.0,"Lithium_g":0.0,"Manganese_g":0.0,
        "Hazardous":"Beryllium oxide, Capacitors","CO2_savings_kg":22.0
    },
    "Mobile": {
        # Average smartphone ~170g
        "Copper_g":15.0,"Gold_g":0.025,"Silver_g":0.20,"Platinum_g":0.0002,"Palladium_g":0.012,
        "Neodymium_g":0.35,"Indium_g":0.07,"Cobalt_g":5.5,"Lithium_g":2.5,"Manganese_g":1.0,
        "Hazardous":"Lithium battery, Rare earth metals","CO2_savings_kg":60.0
    },
    "Mouse": {
        # Standard optical mouse ~100g
        "Copper_g":4.0,"Gold_g":0.0003,"Silver_g":0.002,"Platinum_g":0.0,"Palladium_g":0.0001,
        "Neodymium_g":0.0,"Indium_g":0.0,"Cobalt_g":0.0,"Lithium_g":0.0,"Manganese_g":0.0,
        "Hazardous":"PVC, Electronic microcomponents","CO2_savings_kg":1.1
    },
    "PCB": {
        # Consumer-grade PCB ~200g (motherboard/card). NOT server-grade.
        # Source: Hagelüken 2006, UNEP 2013 — consumer PCB averages
        "Copper_g":100.0,"Gold_g":0.06,"Silver_g":0.35,"Platinum_g":0.002,"Palladium_g":0.015,
        "Neodymium_g":0.05,"Indium_g":0.01,"Cobalt_g":0.05,"Lithium_g":0.0,"Manganese_g":0.0,
        "Hazardous":"Lead, Brominated epoxy resin","CO2_savings_kg":20.0
    },
    "Player": {
        # DVD/Blu-ray player ~1.5kg
        "Copper_g":80.0,"Gold_g":0.006,"Silver_g":0.04,"Platinum_g":0.0005,"Palladium_g":0.001,
        "Neodymium_g":1.0,"Indium_g":0.0,"Cobalt_g":0.0,"Lithium_g":0.0,"Manganese_g":0.0,
        "Hazardous":"Circuit boards, Capacitors","CO2_savings_kg":12.0
    },
    "Printer": {
        # Standard inkjet/laser printer ~7kg
        "Copper_g":300.0,"Gold_g":0.010,"Silver_g":0.07,"Platinum_g":0.001,"Palladium_g":0.002,
        "Neodymium_g":0.8,"Indium_g":0.0,"Cobalt_g":0.0,"Lithium_g":0.0,"Manganese_g":0.0,
        "Hazardous":"Toner dust, Circuit boards","CO2_savings_kg":20.0
    },
    "Television": {
        # 32-inch LED TV ~8kg
        "Copper_g":400.0,"Gold_g":0.020,"Silver_g":0.15,"Platinum_g":0.001,"Palladium_g":0.004,
        "Neodymium_g":0.5,"Indium_g":0.3,"Cobalt_g":0.0,"Lithium_g":0.0,"Manganese_g":0.0,
        "Hazardous":"Lead solder, Rare earth phosphors","CO2_savings_kg":80.0
    },
    "Washing_Machine": {
        # Standard front-load ~65kg
        "Copper_g":900.0,"Gold_g":0.003,"Silver_g":0.025,"Platinum_g":0.0,"Palladium_g":0.0005,
        "Neodymium_g":40.0,"Indium_g":0.0,"Cobalt_g":0.0,"Lithium_g":0.0,"Manganese_g":0.0,
        "Hazardous":"Motor components, Electronic controller","CO2_savings_kg":90.0
    },
}
EWASTE_DATABASE["Washing Machine"] = EWASTE_DATABASE["Washing_Machine"]

# ── USER-DECLARED SIZE MULTIPLIERS ───────────────────────────────────────────
# Camera distance makes bbox area meaningless for estimating physical size.
# Instead we ask the user to declare the size after detection.
# These multipliers scale all metal content relative to the Medium (standard) baseline.
USER_SIZE_MULTIPLIERS = {
    "Mini":     0.55,   # e.g. mini-fridge, small portable, travel adapter
    "Standard": 1.00,   # baseline — the values in EWASTE_DATABASE above
    "Large":    1.60,   # e.g. large washing machine, 55"+ TV, server rack
}

LABELS = ['Battery','Keyboard','Microwave','Mobile','Mouse',
          'PCB','Player','Printer','Television','Washing_Machine']

# ── STATIC FALLBACK RATES (used if Yahoo Finance fetch fails) ────────────────
# Rare earths have no public futures — always static. Precious metals are live.
_STATIC_GOLD_PER_G      = 7200.0   # ₹/g  — fallback only
_STATIC_SILVER_PER_G    = 85.0     # ₹/g
_STATIC_PLATINUM_PER_G  = 2900.0   # ₹/g
_STATIC_PALLADIUM_PER_G = 4200.0   # ₹/g
NEODYMIUM_RATE_PER_G    = 8.5      # ₹/g  — always static (no public ticker)
INDIUM_RATE_PER_G       = 15.0     # ₹/g
COBALT_RATE_PER_G       = 3.2      # ₹/g
LITHIUM_RATE_PER_G      = 1.8      # ₹/g
MANGANESE_RATE_PER_G    = 0.4      # ₹/g

CONDITION_MULTIPLIERS = {"Working":1.0,"Damaged":0.6,"Scrap":0.3}

# ── LOAD MODELS ───────────────────────────────────────────────────────────────

yolo_model = None
if os.path.exists("best.pt"):
    try:
        yolo_model = YOLO("best.pt")
        log.info("✅ YOLOv8 loaded")
    except Exception as e:
        log.warning(f"⚠️  YOLOv8 failed: {e}")

condition_model   = None
CONDITION_CLASSES = ["Damaged","Scrap","Working"]

if os.path.exists("condition_model_final.pth"):
    try:
        cond_net = models.efficientnet_b0(weights=None)
        cond_net.classifier[1] = nn.Linear(cond_net.classifier[1].in_features, 3)
        cond_net.load_state_dict(torch.load("condition_model_final.pth", map_location="cpu"))
        cond_net.eval()
        condition_model = cond_net
        log.info("✅ Condition model loaded")
    except Exception as e:
        log.warning(f"⚠️  Condition model failed: {e}")

condition_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

llm = None
serp_search = None  # kept for compatibility but no longer used for copper price

# Init LLM independently
if GROQ_API_KEY:
    try:
        llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)
        log.info("✅ LLM (Groq LLaMA-3.3-70b) ready")
    except Exception as e:
        log.warning(f"⚠️  LLM failed: {e}")
else:
    log.warning("⚠️  GROQ_API_KEY not set — LLM disabled")

# ══════════════════════════════════════════════════════════════════════════════
# LIVE METALS PRICE CACHE
# All 5 tradeable metals fetched from Yahoo Finance every 30 min.
# Rare earths (Nd, In, Co, Li, Mn) have no public tickers — always static.
# Cache never blocks a scan — prices are pre-fetched in a background task.
# Sources tried in order, first success wins:
#   1. Yahoo Finance futures (GC=F, SI=F, PL=F, PA=F, HG=F) + open.er-api.com FX
#   2. metals.live spot (gold/silver/platinum/palladium/copper) + FX
#   3. FX-adjusted global averages
#   4. Hardcoded static fallbacks
# ══════════════════════════════════════════════════════════════════════════════

_metals_cache = {
    "copper":    {"rate": 850.0,   "unit": "per_kg",  "source": "Fallback"},
    "gold":      {"rate": 7200.0,  "unit": "per_g",   "source": "Fallback"},
    "silver":    {"rate": 85.0,    "unit": "per_g",   "source": "Fallback"},
    "platinum":  {"rate": 2900.0,  "unit": "per_g",   "source": "Fallback"},
    "palladium": {"rate": 4200.0,  "unit": "per_g",   "source": "Fallback"},
    "last_updated": 0.0,
    "source": "Fallback",
}

# Yahoo Finance tickers for each metal
# Copper  HG=F → USD/lb  → ×2.20462 → USD/kg → ×INR
# Gold    GC=F → USD/troy oz → ×0.0321507 → USD/g → ×INR
# Silver  SI=F → USD/troy oz → ×0.0321507 → USD/g → ×INR
# Platinum PL=F → USD/troy oz → ×0.0321507 → USD/g → ×INR
# Palladium PA=F → USD/troy oz → ×0.0321507 → USD/g → ×INR
_YAHOO_TICKERS = {
    "copper":    ("HG=F",  "lb_to_kg",   2.20462),
    "gold":      ("GC=F",  "oz_to_g",    0.0321507),
    "silver":    ("SI=F",  "oz_to_g",    0.0321507),
    "platinum":  ("PL=F",  "oz_to_g",    0.0321507),
    "palladium": ("PA=F",  "oz_to_g",    0.0321507),
}

_STATIC_FALLBACKS = {
    "copper":   850.0,
    "gold":     7200.0,
    "silver":   85.0,
    "platinum": 2900.0,
    "palladium":4200.0,
}

# Global USD→INR rate (cached alongside metals)
_usd_inr_cache = {"rate": 84.0, "last_updated": 0.0}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}


async def _fetch_usd_inr(client) -> float:
    """Fetch live USD→INR rate. Returns 84.0 if unavailable."""
    try:
        r = await client.get("https://open.er-api.com/v6/latest/USD", timeout=5.0)
        if r.status_code == 200:
            rate = float(r.json()["rates"]["INR"])
            _usd_inr_cache["rate"] = rate
            _usd_inr_cache["last_updated"] = time.time()
            return rate
    except Exception as e:
        log.debug(f"FX fetch failed: {e}")
    return _usd_inr_cache["rate"]  # use last known or default 84.0


async def _fetch_yahoo_price(client, ticker: str) -> float | None:
    """Fetch regularMarketPrice from Yahoo Finance v8 API. Returns None on failure."""
    try:
        r = await client.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
            params={"interval": "1d", "range": "1d"},
            timeout=8.0
        )
        if r.status_code == 200:
            return float(r.json()["chart"]["result"][0]["meta"]["regularMarketPrice"])
    except Exception as e:
        log.debug(f"Yahoo {ticker} failed: {e}")
    return None


async def _fetch_all_metal_prices() -> dict:
    """
    Fetch all 5 metal prices. Returns dict {metal: (rate, source)}.
    Each metal tried independently — partial success is fine.
    """
    import httpx as _httpx
    results = {}

    async with _httpx.AsyncClient(headers=HEADERS, follow_redirects=True) as client:

        # Get FX rate once — used for all conversions
        usd_inr = await _fetch_usd_inr(client)
        log.info(f"💱 USD→INR: {usd_inr}")

        for metal, (ticker, conv_type, factor) in _YAHOO_TICKERS.items():

            # ── Try Yahoo Finance ──────────────────────────────────────────
            raw = await _fetch_yahoo_price(client, ticker)
            if raw and raw > 0:
                if conv_type == "lb_to_kg":
                    # copper: USD/lb → INR/kg
                    rate = round(raw * factor * usd_inr, 2)
                else:
                    # precious metals: USD/troy oz → INR/g
                    # raw is USD/troy oz, factor = troy oz per gram = 0.0321507
                    # so USD/g = raw * 0.0321507, then ×INR
                    rate = round(raw * factor * usd_inr, 2)
                log.info(f"✅ {metal.capitalize()} via Yahoo ({ticker}): {raw} → ₹{rate}")
                results[metal] = (rate, "Yahoo Finance Live")
                continue

            # ── Try metals.live ────────────────────────────────────────────
            try:
                r = await client.get(
                    f"https://api.metals.live/v1/spot/{metal}", timeout=5.0
                )
                if r.status_code == 200:
                    data = r.json()
                    price_usd = float(data[0].get("price", 0))
                    if price_usd > 0:
                        if metal == "copper":
                            # metals.live copper: USD/troy oz → INR/kg
                            rate = round((price_usd / 0.0311035) * usd_inr, 2)
                        else:
                            # precious metals: USD/troy oz → INR/g
                            rate = round(price_usd * 0.0321507 * usd_inr, 2)
                        log.info(f"✅ {metal.capitalize()} via metals.live: {price_usd} → ₹{rate}")
                        results[metal] = (rate, "metals.live Live")
                        continue
            except Exception as e:
                log.debug(f"metals.live {metal} failed: {e}")

            # ── FX-adjusted static average ─────────────────────────────────
            # Known USD/g averages for precious metals, USD/kg for copper
            _usd_averages = {
                "copper":    9.20,    # USD/kg
                "gold":      85.0,    # USD/g  (~$2650/troy oz ÷ 31.1)
                "silver":    1.0,     # USD/g  (~$31/troy oz ÷ 31.1)
                "platinum":  30.0,    # USD/g
                "palladium": 32.0,    # USD/g
            }
            avg = _usd_averages.get(metal, 0)
            if avg > 0:
                rate = round(avg * usd_inr, 2) if metal == "copper" else round(avg * usd_inr, 2)
                log.info(f"⚠️  {metal.capitalize()} via FX estimate: ₹{rate}")
                results[metal] = (rate, "FX-adjusted estimate")
                continue

            # ── Hard fallback ──────────────────────────────────────────────
            results[metal] = (_STATIC_FALLBACKS[metal], "Fallback")
            log.warning(f"⚠️  {metal.capitalize()} using hardcoded fallback")

    return results


async def _refresh_metals_cache():
    """Fetch all metal prices and update the global cache."""
    global _metals_cache
    results = await _fetch_all_metal_prices()
    sources = []
    for metal, (rate, source) in results.items():
        _metals_cache[metal]["rate"]   = rate
        _metals_cache[metal]["source"] = source
        sources.append(source)
    _metals_cache["last_updated"] = time.time()
    # Overall source = most authoritative one present
    if "Yahoo Finance Live" in sources:
        _metals_cache["source"] = "Yahoo Finance Live"
    elif "metals.live Live" in sources:
        _metals_cache["source"] = "metals.live Live"
    elif "FX-adjusted estimate" in sources:
        _metals_cache["source"] = "FX-adjusted estimate"
    else:
        _metals_cache["source"] = "Fallback"
    log.info(
        f"💰 Metals cache updated [{_metals_cache['source']}]: "
        f"Cu=₹{_metals_cache['copper']['rate']}/kg "
        f"Au=₹{_metals_cache['gold']['rate']}/g "
        f"Ag=₹{_metals_cache['silver']['rate']}/g "
        f"Pt=₹{_metals_cache['platinum']['rate']}/g "
        f"Pd=₹{_metals_cache['palladium']['rate']}/g"
    )


async def _metals_refresh_loop():
    """Background loop — fetches all metal prices every 30 min."""
    await _refresh_metals_cache()
    while True:
        await __import__("asyncio").sleep(1800)
        await _refresh_metals_cache()


@app.on_event("startup")
async def startup_event():
    import asyncio
    asyncio.create_task(_metals_refresh_loop())
    log.info("🚀 Live metals price background refresh task started (Cu, Au, Ag, Pt, Pd)")


def get_live_rates() -> dict:
    """
    Return current live rates for use in calc_recovery.
    Falls back to static values if cache not yet populated.
    """
    return {
        "copper_per_kg":    _metals_cache["copper"]["rate"],
        "gold_per_g":       _metals_cache["gold"]["rate"],
        "silver_per_g":     _metals_cache["silver"]["rate"],
        "platinum_per_g":   _metals_cache["platinum"]["rate"],
        "palladium_per_g":  _metals_cache["palladium"]["rate"],
        "neodymium_per_g":  NEODYMIUM_RATE_PER_G,
        "indium_per_g":     INDIUM_RATE_PER_G,
        "cobalt_per_g":     COBALT_RATE_PER_G,
        "lithium_per_g":    LITHIUM_RATE_PER_G,
        "manganese_per_g":  MANGANESE_RATE_PER_G,
        "source":           _metals_cache["source"],
        "last_updated":     _metals_cache["last_updated"],
    }

# ── ARIA RAG ENGINE ────────────────────────────────────────────────────────────
try:
    from rag_engine import aria, SUPPORTED_LANGUAGES
    aria.initialize(groq_api_key=GROQ_API_KEY)
    log.info("✅ ARIA RAG engine initialized")
except Exception as e:
    log.warning(f"⚠️  ARIA init failed: {e} — /ask endpoint will be unavailable")
    aria = None
    SUPPORTED_LANGUAGES = {"en": "English"}

# ── HELPERS ───────────────────────────────────────────────────────────────────

def extract_price(text):
    cleaned = re.sub(r'[₹,]|Rs|INR|per kg|/kg','',text)
    for m in re.findall(r'\b\d+(?:\.\d{1,2})?\b', cleaned):
        p = float(m)
        if 500 <= p <= 2000: return p
    return 850.0

def grade_condition(crop_bgr):
    if condition_model is None: return "Working"
    try:
        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        t   = condition_transform(pil).unsqueeze(0)
        with torch.no_grad():
            return CONDITION_CLASSES[condition_model(t).argmax(1).item()]
    except: return "Working"

def run_yolo(image_bytes):
    if yolo_model is None:
        raise RuntimeError("YOLOv8 not loaded. Add best.pt to project root.")
    img_bgr   = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    results   = yolo_model(img_bgr, verbose=False, conf=0.10, iou=0.45)[0]
    annotated = results.plot()
    detections, counts = [], defaultdict(int)
    for box in results.boxes:
        cls_id = int(box.cls[0]); conf = float(box.conf[0])
        label  = yolo_model.names[cls_id]
        x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
        crop = img_bgr[max(0,y1):max(0,y2), max(0,x1):max(0,x2)]
        cond = grade_condition(crop) if crop.size > 0 else "Working"
        detections.append({
            "label":label, "confidence":round(conf,3), "condition":cond,
            "bbox":[x1,y1,x2,y2]
        })
        counts[label] += 1
    return annotated, detections, dict(counts)

def calc_recovery(counts, conditions, rates=None, size_overrides=None):
    """
    Calculate metal recovery and valuation.
    rates:         dict from get_live_rates() — live INR prices per metal.
                   Defaults to cached live rates if not supplied.
    size_overrides: dict {label: "Mini"|"Standard"|"Large"} — user-declared sizes.
                    Defaults to "Standard" (1.0x) for any label not in the dict.
    """
    rates = rates or get_live_rates()
    totals = defaultdict(float); co2 = 0.0; breakdown = []
    size_overrides = size_overrides or {}

    for label, count in counts.items():
        db_key = label.replace("_"," ") if label not in EWASTE_DATABASE else label
        data   = EWASTE_DATABASE.get(db_key, EWASTE_DATABASE.get(label, EWASTE_DATABASE["PCB"]))
        cond   = conditions.get(label,"Working")
        cond_mult = CONDITION_MULTIPLIERS[cond]

        # User-declared size — defaults to Standard if not specified
        size_label = size_overrides.get(label, "Standard")
        size_mult  = USER_SIZE_MULTIPLIERS.get(size_label, 1.0)

        combined_mult = cond_mult * size_mult
        for m in ["Copper_g","Gold_g","Silver_g","Platinum_g","Palladium_g",
                  "Neodymium_g","Indium_g","Cobalt_g","Lithium_g","Manganese_g"]:
            totals[m] += data.get(m,0) * count * combined_mult
        co2 += data.get("CO2_savings_kg",0) * count * size_mult
        breakdown.append({
            "type":label, "count":count, "condition":cond,
            "condition_multiplier":cond_mult,
            "size":size_label, "size_multiplier":round(size_mult,2),
            "combined_multiplier":round(combined_mult,2)
        })

    # Use live rates passed in — all in INR per gram except copper (INR per kg)
    rev = {
        "copper":    totals["Copper_g"]/1000 * rates["copper_per_kg"],
        "gold":      totals["Gold_g"]        * rates["gold_per_g"],
        "silver":    totals["Silver_g"]      * rates["silver_per_g"],
        "platinum":  totals["Platinum_g"]    * rates["platinum_per_g"],
        "palladium": totals["Palladium_g"]   * rates["palladium_per_g"],
        "neodymium": totals["Neodymium_g"]   * rates["neodymium_per_g"],
        "indium":    totals["Indium_g"]      * rates["indium_per_g"],
        "cobalt":    totals["Cobalt_g"]      * rates["cobalt_per_g"],
        "lithium":   totals["Lithium_g"]     * rates["lithium_per_g"],
        "manganese": totals["Manganese_g"]   * rates["manganese_per_g"],
    }

    def fmt(g):
        if g>=1000: return f"{g/1000:.3f}kg"
        if g>=1:    return f"{g:.3f}g"
        return f"{g*1000:.2f}mg"

    return {
        "breakdown": breakdown,
        "metals":    {k.replace("_g","").lower(): fmt(v) for k,v in totals.items()},
        "revenue":   {k:round(v,2) for k,v in rev.items()},
        "total_revenue_inr": round(sum(rev.values()),2),
        "co2_savings_kg":    round(co2,2),
        "co2_trees_equivalent": round(co2/21.77,1),
    }

def to_b64(img_bgr):
    _,buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY,85])
    return base64.b64encode(buf).decode()

# ── ENDPOINTS ─────────────────────────────────────────────────────────────────

@app.get("/")
async def home():
    return FileResponse("index.html") if os.path.exists("index.html") else {"status":"online"}


@app.post("/predict", dependencies=[Depends(verify_api_key)])
@limiter.limit(f"{RATE_LIMIT}/minute")
async def predict(request: Request, file: UploadFile = File(...)):
    """Single image prediction. Requires X-API-Key header."""
    start    = time.time()
    contents = await validate_image(file)
    log.info(f"📥 /predict {len(contents)} bytes from {request.client.host}")

    try:
        annotated_bgr, detections, counts = run_yolo(contents)
        total = sum(counts.values())

        cond_map = defaultdict(list)
        for d in detections: cond_map[d["label"]].append(d["condition"])
        conditions = {l: max(set(c), key=c.count) for l,c in cond_map.items()}

        # Use cached live metal prices — updated every 30 min by background task
        rates        = get_live_rates()
        price_source = rates["source"]
        copper_rate  = rates["copper_per_kg"]
        log.info(f"💰 Using live rates [{price_source}]: Cu=₹{copper_rate}/kg Au=₹{rates['gold_per_g']}/g Ag=₹{rates['silver_per_g']}/g")

        recovery = calc_recovery(counts, conditions, rates=rates)
        hazards  = list(set(
            EWASTE_DATABASE.get(l, EWASTE_DATABASE.get(l.replace("_"," "),{})).get("Hazardous","")
            for l in counts
        ))

        return {
            "total_objects":   total,
            "counts":          counts,
            "detections":      detections,
            "conditions":      conditions,
            "annotated_image": to_b64(annotated_bgr),
            "recovery":        recovery,
            "valuation": {
                "total_inr":      f"₹{recovery['total_revenue_inr']:,.2f}",
                "copper_rate":    f"₹{copper_rate}/kg",
                "gold_rate":      f"₹{rates['gold_per_g']}/g",
                "silver_rate":    f"₹{rates['silver_per_g']}/g",
                "platinum_rate":  f"₹{rates['platinum_per_g']}/g",
                "palladium_rate": f"₹{rates['palladium_per_g']}/g",
                "price_source":   price_source,
                "revenue_detail": {k:f"₹{v:,.2f}" for k,v in recovery["revenue"].items()}
            },
            "sustainability": {
                "co2_saved_kg":     recovery["co2_savings_kg"],
                "trees_equivalent": recovery["co2_trees_equivalent"],
                "co2_message": f"Recycling these {total} items saves {recovery['co2_savings_kg']:.1f} kg CO₂ — equivalent to planting {recovery['co2_trees_equivalent']} trees 🌱"
            },
            "hazardous_materials": [h for h in hazards if h],
            "meta": {"processing_ms": round((time.time()-start)*1000,1), "security":"7-layer"}
        }
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        log.error(f"Predict error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction failed.")


@app.post("/predict/batch", dependencies=[Depends(verify_api_key)])
@limiter.limit("10/minute")
async def predict_batch(request: Request, files: List[UploadFile] = File(...)):
    """Batch prediction up to 20 images. Stricter rate limit."""
    if len(files) > 20:
        raise HTTPException(400, "Max 20 images per batch.")

    all_counts = defaultdict(int); all_det = []; imgs = []

    for f in files:
        try:
            contents = await validate_image(f)
            ann, det, counts = run_yolo(contents)
            for l,c in counts.items(): all_counts[l] += c
            all_det.extend(det)
            imgs.append({"filename":f.filename,"annotated":to_b64(ann),"counts":counts})
        except: continue

    cond_map = defaultdict(list)
    for d in all_det: cond_map[d["label"]].append(d["condition"])
    conds    = {l:max(set(c),key=c.count) for l,c in cond_map.items()}
    recovery = calc_recovery(dict(all_counts), conds, 850.0)

    return {
        "images_processed": len(imgs),
        "total_objects":    sum(all_counts.values()),
        "counts":           dict(all_counts),
        "annotated_images": imgs,
        "recovery":         recovery,
        "valuation":        {"total_inr":f"₹{recovery['total_revenue_inr']:,.2f}"},
        "sustainability":   {
            "co2_saved_kg":     recovery["co2_savings_kg"],
            "trees_equivalent": recovery["co2_trees_equivalent"],
            "co2_message":      f"Recycling saves {recovery['co2_savings_kg']:.1f} kg CO₂ ≈ {recovery['co2_trees_equivalent']} trees 🌱"
        }
    }


@app.get("/recycling-centers", dependencies=[Depends(verify_api_key)])
@limiter.limit("60/minute")
async def recycling_centers(
    request: Request,
    city: str = Query(..., min_length=2, max_length=100),
    lat:  Optional[float] = Query(None, ge=-90,  le=90),
    lng:  Optional[float] = Query(None, ge=-180, le=180)
):
    """Find certified e-waste recyclers. Requires X-API-Key."""
    import httpx
    city = re.sub(r'[^a-zA-Z\s\-]','', city).strip()
    if not city: raise HTTPException(400, "Invalid city.")

    if GOOGLE_MAPS_API_KEY:
        try:
            params = {"query":f"e-waste recycling center in {city}","key":GOOGLE_MAPS_API_KEY}
            if lat and lng: params.update({"location":f"{lat},{lng}","radius":"50000"})
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    "https://maps.googleapis.com/maps/api/place/textsearch/json",
                    params=params, timeout=10)
            places  = resp.json().get("results",[])[:6]
            centers = [{"name":p.get("name"),"address":p.get("formatted_address"),
                        "rating":p.get("rating"),
                        "maps_url":f"https://www.google.com/maps/search/?api=1&query={p.get('name','').replace(' ','+')}+{city}"}
                       for p in places]
            return {"city":city,"centers":centers,"source":"Google Places"}
        except Exception as e:
            log.warning(f"Google Places failed: {e}")

    KNOWN = {
        "Mumbai": [
            {"name": "E-Parisaraa Pvt Ltd — Mumbai", "address": "Plot No. 8A, Andheri East, Mumbai, Maharashtra 400093", "phone": "1800-425-3225", "rating": 4.1, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+Andheri+East+Mumbai"},
            {"name": "Attero Recycling — Mumbai", "address": "Hiranandani Business Park, Powai, Mumbai, Maharashtra 400076", "phone": "1800-200-7867", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/Attero+Recycling+Powai+Mumbai"},
            {"name": "Sims Recycling Solutions", "address": "TTC Industrial Area, Thane-Belapur Road, Navi Mumbai 400710", "phone": "022-27782000", "rating": 3.8, "maps_url": "https://www.google.com/maps/search/Sims+Recycling+Solutions+Navi+Mumbai"},
            {"name": "Eco Recycling Ltd (Ecoreco)", "address": "MIDC Turbhe, Navi Mumbai, Maharashtra 400705", "phone": "022-27680200", "rating": 4.2, "maps_url": "https://www.google.com/maps/search/Eco+Recycling+MIDC+Turbhe+Navi+Mumbai"},
            {"name": "Cerebra Integrated Technologies", "address": "Seepz SEZ, Andheri East, Mumbai, Maharashtra 400096", "phone": None, "rating": 3.9, "maps_url": "https://www.google.com/maps/search/Cerebra+Integrated+Technologies+Seepz+Mumbai"},
        ],
        "Delhi": [
            {"name": "Eco Recycling Ltd — Delhi", "address": "Okhla Industrial Area Phase II, New Delhi 110020", "phone": "011-26388532", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+Okhla+Industrial+Area+Delhi"},
            {"name": "Greenscape Eco Management", "address": "A-68, Sector 63, Noida, Uttar Pradesh 201301", "phone": "0120-4117800", "rating": 4.1, "maps_url": "https://www.google.com/maps/search/Greenscape+Eco+Management+Noida"},
            {"name": "Attero Recycling — Noida HQ", "address": "A-26, Sector 80, Noida, Uttar Pradesh 201305", "phone": "1800-200-7867", "rating": 4.3, "maps_url": "https://www.google.com/maps/search/Attero+Recycling+Noida"},
            {"name": "Karo Sambhav (Drop Point Hub)", "address": "Udyog Vihar Phase IV, Gurugram, Haryana 122015", "phone": "1800-121-8053", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/Karo+Sambhav+e-waste+Gurugram"},
        ],
        "Bangalore": [
            {"name": "E-Parisaraa Pvt Ltd — HQ", "address": "No. 6, 1st Cross, Bommasandra Industrial Area, Bangalore 560099", "phone": "080-27832986", "rating": 4.4, "maps_url": "https://www.google.com/maps/search/E-Parisaraa+Bommasandra+Bangalore"},
            {"name": "Ash Recyclers", "address": "Peenya Industrial Area, Phase 2, Bangalore 560058", "phone": "080-28394000", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/Ash+Recyclers+Peenya+Bangalore"},
            {"name": "Namo e-Waste Management", "address": "Jigani Industrial Area, Anekal, Bangalore 560105", "phone": "080-27826777", "rating": 3.9, "maps_url": "https://www.google.com/maps/search/Namo+e-Waste+Management+Jigani+Bangalore"},
            {"name": "Croma E-Waste Drop Zone", "address": "Orion Mall, Dr. Rajkumar Road, Rajajinagar, Bangalore 560010", "phone": "1800-258-7736", "rating": 4.1, "maps_url": "https://www.google.com/maps/search/Croma+e-waste+drop+Rajajinagar+Bangalore"},
        ],
        "Chennai": [
            {"name": "Tamil Nadu Pollution Control Board", "address": "76, Mount Salai, Guindy, Chennai 600032", "phone": "044-22352031", "rating": 3.7, "maps_url": "https://www.google.com/maps/search/TNPCB+Guindy+Chennai"},
            {"name": "E-Waste Recyclers India", "address": "SIDCO Industrial Estate, Ambattur, Chennai 600098", "phone": "044-26253900", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+Ambattur+Chennai"},
            {"name": "Cerebra Integrated Technologies — Chennai", "address": "Perungudi IT Park, Old Mahabalipuram Road, Chennai 600096", "phone": None, "rating": 3.8, "maps_url": "https://www.google.com/maps/search/Cerebra+Integrated+Technologies+Perungudi+Chennai"},
            {"name": "Green Cubes Technology", "address": "Sholinganallur, Chennai, Tamil Nadu 600119", "phone": "044-24501234", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+Sholinganallur+Chennai"},
        ],
        "Hyderabad": [
            {"name": "Ramky Enviro Engineers Ltd", "address": "Ramky Grandiose, Gachibowli, Hyderabad 500032", "phone": "040-23115885", "rating": 4.2, "maps_url": "https://www.google.com/maps/search/Ramky+Enviro+Engineers+Gachibowli+Hyderabad"},
            {"name": "E-Parisaraa — Hyderabad", "address": "IDA Jeedimetla, Hyderabad, Telangana 500055", "phone": "1800-425-3225", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/E-Parisaraa+Jeedimetla+Hyderabad"},
            {"name": "Trishyiraya Recycling India", "address": "Plot 22, IDA Nacharam, Hyderabad 500076", "phone": "040-27151234", "rating": 3.9, "maps_url": "https://www.google.com/maps/search/Trishyiraya+Recycling+Nacharam+Hyderabad"},
        ],
        "Pune": [
            {"name": "Eco Recycling Ltd — Pune", "address": "MIDC Bhosari, Pune, Maharashtra 411026", "phone": "020-27132900", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+MIDC+Bhosari+Pune"},
            {"name": "Hulladek Recycling", "address": "Hadapsar Industrial Estate, Hadapsar, Pune 411013", "phone": "1800-123-4797", "rating": 4.3, "maps_url": "https://www.google.com/maps/search/Hulladek+Recycling+Hadapsar+Pune"},
            {"name": "Greenzon Recycling", "address": "Sanaswadi, Shirur, Pune, Maharashtra 412208", "phone": "020-66041234", "rating": 3.9, "maps_url": "https://www.google.com/maps/search/Greenzon+Recycling+Sanaswadi+Pune"},
        ],
        "Kolkata": [
            {"name": "Saaki Greens Pvt Ltd", "address": "Salt Lake Sector V, Kolkata, West Bengal 700091", "phone": "033-23579000", "rating": 3.9, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+Salt+Lake+Kolkata"},
            {"name": "West Bengal Pollution Control Board", "address": "Paribesh Bhavan, 10A, Block LA, Sector III, Salt Lake, Kolkata 700098", "phone": "033-23359002", "rating": 3.7, "maps_url": "https://www.google.com/maps/search/WBPCB+Salt+Lake+Kolkata"},
            {"name": "Prashant Environment Technologies", "address": "Howrah Industrial Area, Howrah, West Bengal 711101", "phone": "033-26387000", "rating": 3.8, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+Howrah+Kolkata"},
        ],
        "Ahmedabad": [
            {"name": "Gujarat Enviro Protection & Infrastructure Ltd", "address": "GIDC Naroda, Ahmedabad, Gujarat 382330", "phone": "079-22821200", "rating": 3.8, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+GIDC+Naroda+Ahmedabad"},
            {"name": "Attero Recycling — Ahmedabad", "address": "Sanand GIDC, Ahmedabad, Gujarat 382110", "phone": "1800-200-7867", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/Attero+Recycling+Sanand+Ahmedabad"},
        ],
        "Jaipur": [
            {"name": "Rajasthan State Pollution Control Board", "address": "4, Jhalana Institutional Area, Jaipur, Rajasthan 302004", "phone": "0141-2702955", "rating": 3.7, "maps_url": "https://www.google.com/maps/search/RSPCB+Jhalana+Jaipur"},
            {"name": "Karo Sambhav Drop Point — Jaipur", "address": "Vaishali Nagar, Jaipur, Rajasthan 302021", "phone": "1800-121-8053", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/e-waste+drop+Vaishali+Nagar+Jaipur"},
        ],
        "Surat": [
            {"name": "GSECL E-Waste Facility", "address": "GIDC Sachin, Surat, Gujarat 394230", "phone": "0261-2397000", "rating": 3.7, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+GIDC+Sachin+Surat"},
        ],
        "Lucknow": [
            {"name": "UP Pollution Control Board", "address": "Lucknow, Uttar Pradesh 226001", "phone": "0522-2611200", "rating": 3.6, "maps_url": "https://www.google.com/maps/search/UPPCB+e-waste+Lucknow"},
            {"name": "Attero Recycling — Lucknow", "address": "Amausi Industrial Area, Lucknow, UP 226009", "phone": "1800-200-7867", "rating": 4.0, "maps_url": "https://www.google.com/maps/search/e-waste+recycling+Amausi+Lucknow"},
        ],
        "Chandigarh": [
            {"name": "Attero Recycling — Roorkee Plant (nearest major)", "address": "SIDCUL Industrial Area, Haridwar Road, Roorkee 247667", "phone": "1800-200-7867", "rating": 4.3, "maps_url": "https://www.google.com/maps/search/Attero+Recycling+Roorkee"},
            {"name": "Punjab Pollution Control Board", "address": "PPCB Head Office, Vatika, Nabha Road, Patiala 147001", "phone": "0175-2216904", "rating": 3.6, "maps_url": "https://www.google.com/maps/search/PPCB+e-waste+Chandigarh"},
        ],
    }
    ALIASES = {
        "bengaluru":   "Bangalore",
        "bombay":      "Mumbai",
        "madras":      "Chennai",
        "calcutta":    "Kolkata",
        "new delhi":   "Delhi",
        "ncr":         "Delhi",
        "gurugram":    "Delhi",
        "gurgaon":     "Delhi",
        "noida":       "Delhi",
        "navi mumbai": "Mumbai",
        "thane":       "Mumbai",
        "pimpri":      "Pune",
        "pcmc":        "Pune",
    }
    cl  = city.lower().strip()
    key = ALIASES.get(cl) or next((k for k in KNOWN if k.lower() in cl or cl in k.lower()),None)
    centers = KNOWN.get(key,[
        {"name":"E-Parisaraa (National)","address":"Visit e-parisaraa.com","phone":"1800-425-3225","rating":None,"maps_url":f"https://www.google.com/maps/search/e-waste+recycling+{city.replace(' ','+')}"},
        {"name":"Attero Recycling (National)","address":"Visit attero.in","phone":"1800-200-7867","rating":None,"maps_url":f"https://www.google.com/maps/search/Attero+{city.replace(' ','+')}"},
        {"name":"CPCB Authorized Recyclers","address":"cpcb.nic.in","phone":"011-43102030","rating":None,"maps_url":f"https://www.google.com/maps/search/e-waste+recycling+{city.replace(' ','+')}"},
    ])
    return {"city":key or city,"centers":centers,"source":"Curated CPCB list"}


@app.get("/health")
async def health():
    return {
        "status":  "online",
        "version": "3.1.0",
        "security_layers": {
            "1_api_key_auth":    "active — X-API-Key header required on all protected endpoints",
            "2_rate_limiting":   f"active — {RATE_LIMIT} requests/minute per IP (slowapi)",
            "3_input_validation":"active — MIME type, file size, image dimensions validated",
            "4_cors":            f"active — allowed origins: {ALLOWED_ORIGINS}",
            "5_security_headers":"active — XSS, CSP, X-Frame-Options, Referrer-Policy",
            "6_secret_mgmt":     "active — all keys loaded from .env, none hardcoded",
            "7_audit_logging":   f"active — all requests logged to {AUDIT_DB}",
        },
        "models": {
            "yolo":      yolo_model is not None,
            "condition": condition_model is not None,
            "llm":       llm is not None,
        }
    }


@app.get("/audit/stats", dependencies=[Depends(verify_api_key)])
async def audit_stats(request: Request):
    """Request audit log summary. Requires X-API-Key."""
    conn = sqlite3.connect(AUDIT_DB)
    cur  = conn.cursor()
    cur.execute("""
        SELECT endpoint, COUNT(*) as total, SUM(blocked) as blocked, AVG(duration_ms) as avg_ms
        FROM request_log GROUP BY endpoint ORDER BY total DESC
    """)
    rows = cur.fetchall()
    cur.execute("SELECT COUNT(*) FROM request_log WHERE blocked=1")
    blocked_total = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM request_log")
    total = cur.fetchone()[0]
    conn.close()
    return {
        "total_requests": total,
        "total_blocked":  blocked_total,
        "by_endpoint":    [{"endpoint":r[0],"requests":r[1],"blocked":r[2],"avg_ms":round(r[3] or 0,1)} for r in rows]
    }


@app.get("/copper-price")
async def get_copper_price():
    """
    Returns all currently cached live metal prices.
    Cache refreshes every 30 minutes via background task.
    """
    age_seconds = time.time() - _metals_cache["last_updated"]
    rates = get_live_rates()
    return {
        "source":           rates["source"],
        "cache_age_seconds": round(age_seconds, 0),
        "cache_age_human":  f"{int(age_seconds//60)}m {int(age_seconds%60)}s ago",
        "next_refresh_in":  f"{max(0, int(1800 - age_seconds))}s",
        "prices": {
            "copper_inr_per_kg":    rates["copper_per_kg"],
            "gold_inr_per_g":       rates["gold_per_g"],
            "silver_inr_per_g":     rates["silver_per_g"],
            "platinum_inr_per_g":   rates["platinum_per_g"],
            "palladium_inr_per_g":  rates["palladium_per_g"],
            "neodymium_inr_per_g":  rates["neodymium_per_g"],
            "indium_inr_per_g":     rates["indium_per_g"],
            "cobalt_inr_per_g":     rates["cobalt_per_g"],
            "lithium_inr_per_g":    rates["lithium_per_g"],
            "manganese_inr_per_g":  rates["manganese_per_g"],
        },
        "individual_sources": {
            m: _metals_cache[m]["source"]
            for m in ["copper","gold","silver","platinum","palladium"]
        }
    }


@app.get("/categories")
async def categories():
    return {"categories": LABELS, "database": EWASTE_DATABASE}




# ══════════════════════════════════════════════════════════════════════════════
# RECALCULATE — user-declared size override
# ══════════════════════════════════════════════════════════════════════════════

class RecalcRequest(BaseModel):
    counts:         dict               = Field(..., description="Label → count from /predict")
    conditions:     dict               = Field(..., description="Label → condition from /predict")
    size_overrides: dict               = Field(default_factory=dict,
                                              description="Label → 'Mini'|'Standard'|'Large'")

@app.post("/recalculate", dependencies=[Depends(verify_api_key)])
@limiter.limit("60/minute")
async def recalculate(request: Request, body: RecalcRequest):
    """
    Re-run valuation with user-declared sizes — uses current live metal prices.
    No image re-upload needed.
    """
    clean_sizes = {
        k: v for k, v in body.size_overrides.items()
        if v in USER_SIZE_MULTIPLIERS
    }
    rates    = get_live_rates()
    recovery = calc_recovery(
        body.counts, body.conditions,
        rates=rates, size_overrides=clean_sizes
    )
    total = sum(body.counts.values())
    return {
        "recovery": recovery,
        "valuation": {
            "total_inr":      f"₹{recovery['total_revenue_inr']:,.2f}",
            "copper_rate":    f"₹{rates['copper_per_kg']}/kg",
            "gold_rate":      f"₹{rates['gold_per_g']}/g",
            "silver_rate":    f"₹{rates['silver_per_g']}/g",
            "platinum_rate":  f"₹{rates['platinum_per_g']}/g",
            "palladium_rate": f"₹{rates['palladium_per_g']}/g",
            "price_source":   rates["source"],
            "revenue_detail": {k: f"₹{v:,.2f}" for k,v in recovery["revenue"].items()}
        },
        "sustainability": {
            "co2_saved_kg":     recovery["co2_savings_kg"],
            "trees_equivalent": recovery["co2_trees_equivalent"],
            "co2_message": f"Recycling these {total} items saves {recovery['co2_savings_kg']:.1f} kg CO₂ — equivalent to planting {recovery['co2_trees_equivalent']} trees 🌱"
        },
        "size_overrides": clean_sizes,
        "available_sizes": USER_SIZE_MULTIPLIERS
    }

# ══════════════════════════════════════════════════════════════════════════════
# ARIA RAG CHATBOT ENDPOINT
# ══════════════════════════════════════════════════════════════════════════════

class ChatMessage(BaseModel):
    role:    str   # "user" or "assistant"
    content: str

class AskRequest(BaseModel):
    question:     str                        = Field(..., min_length=1, max_length=1000)
    history:      list[ChatMessage]          = Field(default_factory=list)
    scan_context: Optional[dict]             = Field(None, description="Pass /predict response here for context-aware answers")
    lang:         str                        = Field("en", description="ISO 639-1 language code: en, hi, ta, bn, mr")

@app.post("/ask", dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def ask_aria(request: Request, body: AskRequest):
    """
    ARIA — E-waste AI assistant with RAG.
    Pass your question, optional conversation history, optional scan context, and language.
    """
    if aria is None or not aria.ready:
        raise HTTPException(status_code=503, detail="ARIA is not available. Check GROQ_API_KEY and chromadb installation.")

    # Sanitize language code
    lang = body.lang if body.lang in SUPPORTED_LANGUAGES else "en"

    history = [{"role": m.role, "content": m.content} for m in body.history]

    result = aria.ask(
        question=body.question,
        history=history,
        scan_context=body.scan_context,
        lang=lang
    )

    log.info(f"💬 /ask [{lang}] '{body.question[:60]}...' → {len(result['answer'])} chars")

    return {
        "answer":           result["answer"],
        "sources_preview":  result.get("sources", []),
        "lang":             lang,
        "lang_name":        SUPPORTED_LANGUAGES.get(lang, "English"),
        "fallback":         result.get("fallback", False),
        "aria_version":     "1.0"
    }


@app.get("/ask/languages")
async def get_supported_languages():
    """Returns list of languages ARIA supports."""
    return {"supported_languages": SUPPORTED_LANGUAGES}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)