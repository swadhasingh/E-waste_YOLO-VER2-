# ⚡ E-Waste Urban Miner v3.2

> **AI-powered e-waste detection · condition grading · user-declared size valuation · live copper pricing · CO₂ calculator · recycling locator · RAG chatbot · 7-layer security**

---
Landing Page Link: https://xsasha200318x-ewaste-urban-miner.hf.space/ 

## 🧠 What It Does

**E-Waste Urban Miner** is a full-stack AI application that helps identify, grade, and value electronic waste from a single photograph. Point your camera at any pile of discarded electronics — the app detects what's there, grades its condition, asks you to declare the physical size of each item for accurate valuation, estimates its scrap metal value in **₹ INR** using a live copper price fetched automatically on startup, calculates how much CO₂ recycling saves, locates the nearest certified recycling center, and lets you talk to **ARIA** — an AI assistant that knows everything about e-waste regulations, safe disposal, and metal recovery.

Built to empower informal recyclers, scrap dealers, and sustainability initiatives with professional-grade tools that were previously unavailable to them.

---

## 🌟 Key Features

| Feature | Description |
|---|---|
| 🔍 **Object Detection** | Identifies 10 categories of e-waste using a custom-trained YOLOv8 model |
| ⚙️ **Condition Grading** | Classifies each item as `Working`, `Damaged`, or `Scrap` using EfficientNet-B0 |
| ⚖️ **User-Declared Size** | After detection, user selects Mini / Standard / Large per item for accurate valuation |
| 💰 **Metal Valuation** | Estimates value based on Cu, Au, Ag, Pt, Pd + rare earths (Nd, In, Co, Li, Mn) |
| 💱 **Live Copper Price** | Fetches live copper price on startup via Yahoo Finance + FX rate — cached, never blocks scans |
| 🌱 **CO₂ Savings** | Calculates kg of CO₂ avoided by recycling vs. virgin mining, with tree equivalents |
| ⚠️ **Hazard Alerts** | Flags hazardous materials (Lead, Cadmium, Lithium, BFRs) in detected items |
| 📍 **Recycling Locator** | Finds certified e-waste recycling centers across 12 Indian cities |
| 📦 **Batch Processing** | Analyze up to 20 images simultaneously |
| 📷 **Webcam Support** | Capture and analyze live from your device camera |
| 🤖 **ARIA Chatbot** | RAG-powered AI assistant — ChromaDB + LLaMA-3.3-70b, multilanguage-ready |
| 🔒 **7-Layer Security** | API auth, rate limiting, input validation, CORS, headers, secrets, audit logging |

---

## ⚖️ User-Declared Size System

Camera distance makes bounding box area meaningless for estimating physical size — a full-size washing machine photographed from 5 metres looks the same pixel count as a miniature one. Rather than using a misleading bbox-based estimate, the app asks the user directly.

After every scan, a size selector panel appears under the detected objects card. For each unique detected item, the user picks:

| Size | Multiplier | Example |
|---|---|---|
| **Mini** | 0.55× | Portable device, travel adapter, small PCB |
| **Standard** | 1.00× | Baseline — average consumer-grade unit |
| **Large** | 1.60× | Large washing machine, 55"+ TV, server board |

Hitting **⚡ Recalculate** calls `/recalculate` and instantly updates metals, total value, CO₂, and rare earth rows — no image re-upload needed. ARIA's scan context also refreshes with the corrected sizes.

---

## 💱 Live Copper Price System

SerpAPI has been fully removed. Copper price is now fetched via direct HTTP on app startup and cached for 30 minutes, refreshed automatically in a background task. Scans are never blocked waiting for a price lookup.

**Sources tried in order (first success wins):**
1. Yahoo Finance (`HG=F` copper futures) + live USD→INR exchange rate
2. metals.live spot price + live USD→INR exchange rate
3. Live USD→INR rate × global copper average (~$9.20/kg)
4. Hardcoded ₹850/kg if all HTTP sources fail

**To check the current price:**
```bash
curl http://localhost:8000/copper-price
```

---

## 🤖 ARIA — AI Chatbot

ARIA (Autonomous Recycling Intelligence Assistant) is a RAG-powered chatbot embedded as a floating chat bubble at the bottom-right of every page.

**What ARIA knows:** Indian e-waste regulations (CPCB, E-Waste Rules 2016/2022, EPR), hazardous materials and health risks, safe disposal guides for all 10 categories, metal composition and INR value, CO₂ savings data, certified recycling programs, and informal recycler tips.

**Smart scan context:** After a scan and recalculate, ARIA automatically receives updated results and answers questions about your specific detected items.

**Multilanguage:** English · हिन्दी · தமிழ் · বাংলা · मराठी — switch from the language selector in the chat panel.

---

## 🗂️ Detected E-Waste Categories

`Battery` · `Keyboard` · `Microwave` · `Mobile` · `Mouse` · `PCB` · `Player` · `Printer` · `Television` · `Washing Machine`

---

## 📁 Project Structure

```
├── main.py                    ← FastAPI backend (v3.2) — all endpoints + security
├── rag_engine.py              ← ARIA RAG engine — ChromaDB + knowledge base + Groq
├── index.html                 ← Frontend UI — cyberpunk + size selector + ARIA chat
├── etl_pipeline.py            ← ETL data pipeline (scrape → clean → organize)
├── best.pt                    ← YOLOv8 trained weights (you provide)
├── condition_model_final.pth  ← EfficientNet condition grader weights (you provide)
├── .env                       ← API keys (never commit this)
├── .env.template              ← Template — copy to .env and fill in
├── requirements.txt           ← All Python dependencies
├── Dockerfile                 ← Docker container definition
├── docker-compose.yml         ← Docker Compose for one-command startup
├── logs/                      ← Auto-created: app.log + audit.db (SQLite)
├── rag_db/                    ← Auto-created: ChromaDB vector store
└── static/                    ← Optional static assets
```

---

## 🚀 Getting Started

### Step 1 — Clone and enter the project

```bash
git clone <your-repo-url>
cd e-waste-urban-miner
```

### Step 2 — Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### Step 3 — Install dependencies

```bash
pip install fastapi uvicorn ultralytics torch torchvision opencv-python \
            pillow python-dotenv langchain-groq langchain-community \
            langchain-core httpx slowapi pydantic \
            chromadb sentence-transformers
```

Or: `pip install -r requirements.txt`

> For GPU: install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/) first.

### Step 4 — Set up environment variables

```bash
cp .env.template .env
```

Edit `.env`:

```env
# Required — powers ARIA chatbot
GROQ_API_KEY=your_groq_key_here

# Optional — Google Places live search for recycling centers
GOOGLE_MAPS_API_KEY=your_google_maps_key_here

# Required — API auth key for all protected endpoints
# Generate: python3 -c "import secrets; print(secrets.token_hex(32))"
API_SECRET_KEY=your_generated_secret_key_here

# Optional — allowed CORS origins for production
ALLOWED_ORIGINS=*

# Optional — rate limit per IP (default: 30/min)
RATE_LIMIT_PER_MINUTE=30
```

> **No SerpAPI key needed.** Copper prices fetch automatically via Yahoo Finance — no subscription required.

- **GROQ_API_KEY** → [console.groq.com](https://console.groq.com) — free tier
- **GOOGLE_MAPS_API_KEY** → [console.cloud.google.com](https://console.cloud.google.com) — optional

### Step 5 — Add model weights

Place in project root:
```
best.pt                    ← YOLOv8 detection weights
condition_model_final.pth  ← EfficientNet condition grader weights
```

### Step 6 — Set the API key in index.html

Find this line near the top of the `<script>` section in `index.html`:

```javascript
const API_KEY = localStorage.getItem('ewaste_api_key') || 'dev-key-change-in-production';
```

**Option A** — hardcode (simplest for local dev):
```javascript
const API_KEY = 'your_API_SECRET_KEY_value';
```

**Option B** — set once in browser console:
```javascript
localStorage.setItem('ewaste_api_key', 'your_API_SECRET_KEY_value');
```

### Step 7 — Run

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

On startup you will see:
```
✅ YOLOv8 loaded
✅ Condition model loaded
✅ LLM (Groq LLaMA-3.3-70b) ready
✅ ARIA RAG engine initialized
🚀 Copper price background refresh task started
💰 Copper cache updated: ₹XXXX/kg [Yahoo Finance Live]
```

### Step 8 — Open the app

```
http://localhost:8000
```

---

## 🐳 Running with Docker

```bash
docker-compose up --build          # build and start
docker-compose up -d --build       # background
docker-compose down                # stop
```

Manual:
```bash
docker build -t ewaste-urban-miner .
docker run -p 8000:8000 --env-file .env ewaste-urban-miner
```

---

## 📡 API Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/` | — | Serves index.html |
| `GET` | `/health` | — | Service health + security layer status |
| `GET` | `/categories` | — | All supported e-waste categories |
| `GET` | `/copper-price` | — | Current cached copper price + source + cache age |
| `POST` | `/predict` | ✅ | Single image detection + valuation |
| `POST` | `/predict/batch` | ✅ | Batch detection (up to 20 images) |
| `POST` | `/recalculate` | ✅ | Re-run valuation with user-declared sizes |
| `GET` | `/recycling-centers?city=Mumbai` | ✅ | Find recycling centers by city |
| `POST` | `/ask` | ✅ | ARIA chatbot (RAG + LLaMA-3.3) |
| `GET` | `/ask/languages` | — | Supported chatbot languages |
| `GET` | `/audit/stats` | ✅ | Request audit log summary |

All ✅ endpoints require `X-API-Key` header.

### `/recalculate` body

```json
{
  "counts":         { "Mobile": 1, "PCB": 2 },
  "conditions":     { "Mobile": "Working", "PCB": "Damaged" },
  "size_overrides": { "Mobile": "Standard", "PCB": "Large" },
  "copper_rate":    1205.25,
  "price_source":   "Yahoo Finance Live"
}
```

Valid sizes: `"Mini"` (0.55×) · `"Standard"` (1.0×) · `"Large"` (1.6×)

---

## 🔒 7-Layer Security System

| Layer | Mechanism | Detail |
|---|---|---|
| **1 — API Key Auth** | `X-API-Key` header | All protected endpoints require a valid key |
| **2 — Rate Limiting** | slowapi (per IP) | 30 req/min for `/predict`, 10 req/min for batch |
| **3 — Input Validation** | MIME + size + dimension | Rejects corrupt, oversized, or wrong-format files |
| **4 — CORS Restriction** | Configurable origins | Set `ALLOWED_ORIGINS` in `.env` for production |
| **5 — Security Headers** | HTTP response headers | X-Frame-Options, X-XSS-Protection, CSP, Referrer-Policy |
| **6 — Secret Management** | `.env` + `python-dotenv` | No keys hardcoded anywhere in source |
| **7 — Audit Logging** | SQLite (`logs/audit.db`) | Every request logged: IP, endpoint, status, duration, blocked |

---

## 🏗️ System Architecture

```
User (Browser)
      │
      ▼
  index.html  ←── Cyberpunk UI + size selector + ARIA floating chat
      │
      │  HTTP + X-API-Key
      ▼
┌──────────────────────────────────────────────┐
│             FastAPI (main.py v3.2)           │  ← Security middleware (7 layers)
│                                              │
│  /predict      ──► YOLOv8                   │──► EfficientNet-B0 ──► Metal Engine
│  /recalculate  ──► calc_recovery()          │──► size_overrides applied → JSON
│  /ask          ──► rag_engine.py            │──► ChromaDB ──► Groq LLaMA-3.3
│  /copper-price ──► _copper_cache            │──► background task refreshes every 30min
│  /recycling-centers                         │──► Google Places / CPCB curated list
└──────────────────────────────────────────────┘
      │
      ▼
  logs/audit.db   (SQLite — every request)
  rag_db/         (ChromaDB — auto-created on first run)
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Detection Model** | YOLOv8n (Ultralytics) — custom trained |
| **Condition Model** | EfficientNet-B0 (PyTorch / torchvision) |
| **Backend API** | FastAPI + Uvicorn |
| **Security** | slowapi, APIKeyHeader, SQLite audit log |
| **RAG Engine** | ChromaDB + sentence-transformers (`all-MiniLM-L6-v2`) |
| **LLM** | Groq — LLaMA-3.3-70b-versatile |
| **LLM Orchestration** | LangChain (langchain-groq, langchain-core) |
| **Image Processing** | OpenCV, Pillow |
| **Live Price Fetch** | Yahoo Finance (HG=F) + open.er-api.com — no API key needed |
| **Recycling Locator** | Google Places API + curated CPCB fallback (12 cities) |
| **Frontend** | Vanilla HTML/CSS/JS — cyberpunk UI |
| **Dataset Collection** | Bing + DuckDuckGo image search |
| **Annotation** | Roboflow |
| **Training Environment** | Kaggle (T4 GPU) |
| **Containerization** | Docker + Docker Compose |

---

## 🏋️ Model Training

### Dataset

Built from scratch — images scraped for all 10 categories across working, damaged, and scrapped conditions:
- **Bing Image Search** — targeted queries per category
- **DuckDuckGo Image Search** — additional images to reduce source bias

### Annotation — Roboflow

Bounding boxes drawn per label, augmented (flip, rotation, brightness, blur), split 70/20/10, exported in YOLOv8 format.

### YOLOv8 (Object Detection)

```bash
yolo train model=yolov8n.pt data=data.yaml epochs=100 imgsz=640 batch=16
```

### EfficientNet-B0 (Condition Grading)

3-class head (`Working`, `Damaged`, `Scrap`) fine-tuned on cropped bounding box regions. Input: 224×224, ImageNet normalization.

---

## 📊 Metal Database & Valuation

Values are UNEP/StEP consumer-grade averages for a Standard (1.0×) sized unit. Final valuation applies:

```
metal_grams × condition_multiplier × size_multiplier × metal_rate_per_gram
```

Condition: `Working × 1.0` · `Damaged × 0.6` · `Scrap × 0.3`
Size: `Mini × 0.55` · `Standard × 1.0` · `Large × 1.6`

---

## ❓ Troubleshooting

**`ModuleNotFoundError: No module named 'chromadb'`**
```bash
pip install chromadb sentence-transformers
```

**`RuntimeError: YOLOv8 not loaded`**
Place `best.pt` in the project root.

**`401 Unauthorized`**
Match `API_SECRET_KEY` in `.env` with the key set in `index.html`. See Step 6.

**Copper price shows "Fallback"**
```bash
curl http://localhost:8000/copper-price
```
If source is `"Fallback"`, Yahoo Finance and metals.live are unreachable from your network. The app still works using ₹850/kg.

**ARIA replies "not available"**
Check `GROQ_API_KEY` in `.env` and that `chromadb` + `sentence-transformers` are installed.

**Webcam shows no video**
Requires HTTPS on non-localhost domains. Works over HTTP on `localhost`.

**Port already in use**
```bash
uvicorn main:app --host 0.0.0.0 --port 8080
```

---

## 📄 License

Built for academic and sustainability purposes.

---

*Built with ❤️ using YOLOv8 · EfficientNet · FastAPI · ChromaDB · LLaMA-3.3 · Roboflow · Kaggle*
