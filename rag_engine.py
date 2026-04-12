"""
rag_engine.py — ARIA (Autonomous Recycling Intelligence Assistant)
E-Waste Urban Miner v3.1

Architecture:
  • Knowledge base built from structured text chunks (no PDF dependency)
  • ChromaDB — local persistent vector store (sentence-transformers embeddings)
  • Groq LLaMA-3.3-70b — fast, smart LLM responses
  • Multilanguage-ready: language detection field in every request,
    per-language system prompt switching (add prompts to LANG_PROMPTS dict)
  • Conversation memory: last N turns passed per request
  • Context-aware: scan results can be injected for post-scan questions

FUTURE MULTILANGUAGE:
  1. Add entry to LANG_PROMPTS dict with ISO 639-1 code
  2. Install: pip install langdetect  (auto-detect if user doesn't specify)
  3. Pass lang="hi" / "ta" / "bn" in the /ask request body
"""

import os
import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger("ewaste.rag")

# ── KNOWLEDGE BASE ─────────────────────────────────────────────────────────────
# Structured as (doc_id, category, text) tuples.
# Add more chunks freely — ChromaDB handles it.

KNOWLEDGE_BASE = [

    # ── CPCB / LEGAL FRAMEWORK ─────────────────────────────────────────────────
    ("law_001", "regulations",
     "The E-Waste (Management) Rules 2016, amended in 2018 and 2022, are the primary Indian "
     "regulations governing electronic waste. Under these rules, producers, dealers, refurbishers, "
     "and recyclers all have defined Extended Producer Responsibility (EPR) obligations. Producers "
     "must register with the Central Pollution Control Board (CPCB) and meet annual collection targets."),

    ("law_002", "regulations",
     "The CPCB (Central Pollution Control Board) maintains a directory of authorized e-waste "
     "dismantlers and recyclers across India. Only CPCB-authorized facilities should receive "
     "e-waste — unregulated 'kabadiwallas' often use acid baths and open burning, releasing "
     "toxic fumes and contaminating soil and groundwater."),

    ("law_003", "regulations",
     "Under EPR (Extended Producer Responsibility), electronics manufacturers must take back "
     "their products at end-of-life. Brands like Apple, Samsung, HP, Dell, and Lenovo have "
     "official take-back programs in India. Consumers can return old devices directly to "
     "authorized service centers for responsible recycling — often for free."),

    ("law_004", "regulations",
     "The Basel Convention, ratified by India, controls transboundary movement of hazardous "
     "wastes. India cannot legally export e-waste to developing countries. All e-waste generated "
     "in India must be processed within the country by CPCB-authorized recyclers."),

    ("law_005", "regulations",
     "E-waste penalties in India: Under the Environment Protection Act 1986, illegal dumping of "
     "e-waste can attract imprisonment up to 5 years and fines up to ₹1 lakh per day of "
     "violation. Corporate violators face cancellation of EPR certificates and public disclosure."),

    # ── HAZARDOUS MATERIALS ────────────────────────────────────────────────────
    ("haz_001", "hazardous",
     "Lead (Pb) is found in CRT monitors, solder joints on PCBs, and older batteries. "
     "Lead exposure causes neurological damage, especially in children. It accumulates in "
     "bone and blood and has no safe threshold. Never break open CRT screens — the glass "
     "contains up to 4 kg of lead. Always hand CRTs to certified recyclers."),

    ("haz_002", "hazardous",
     "Mercury is present in flat-panel display backlights (CCFL lamps), thermostats, and "
     "some batteries. Mercury vapor is highly toxic — causes kidney damage, neurological "
     "disorders, and tremors. Broken fluorescent backlights must be handled with gloves and "
     "disposed at hazardous waste collection points, never in general bins."),

    ("haz_003", "hazardous",
     "Cadmium is found in NiCd rechargeable batteries, some solar panels, and older "
     "semiconductors. It is a known carcinogen that accumulates in the kidneys. "
     "A single AA NiCd battery can contaminate 600,000 litres of water. "
     "Battery recycling is mandatory — look for Attero or E-Parisaraa drop points."),

    ("haz_004", "hazardous",
     "Brominated Flame Retardants (BFRs) coat PCBs, plastic casings, and cables. "
     "When burned (as in informal recycling), they release dioxins and furans — "
     "some of the most toxic substances known, linked to cancer and endocrine disruption. "
     "This is why open burning of e-waste is a criminal act in India."),

    ("haz_005", "hazardous",
     "Lithium-ion batteries (in mobiles, laptops, power banks) are a fire and explosion risk "
     "if punctured, crushed, or short-circuited. Never put lithium batteries in household "
     "bins or luggage. They must be discharged fully before disposal. Many supermarkets "
     "and electronics stores (Croma, Reliance Digital) accept batteries for free."),

    ("haz_006", "hazardous",
     "Hexavalent Chromium (Cr VI) is used in metal plating on electronic components. "
     "It is a powerful carcinogen and easily leaches into groundwater from landfills. "
     "Beryllium is found in some connectors and switches — its dust causes chronic "
     "berylliosis, an incurable lung disease. Both require specialist handling."),

    # ── SAFE DISPOSAL GUIDES ───────────────────────────────────────────────────
    ("disp_001", "disposal",
     "How to safely dispose of a mobile phone in India: "
     "1. Back up your data. "
     "2. Factory reset and remove SIM/memory cards. "
     "3. Do NOT throw in general waste or give to unregulated kabadiwalla. "
     "4. Drop at brand take-back (Samsung, Apple stores) or call Attero (1800-200-7867). "
     "5. Alternatively, use Cashify or OLX if phone still has resale value."),

    ("disp_002", "disposal",
     "How to safely dispose of a laptop: "
     "1. Back up and wipe the hard drive (use DBAN software — one pass is enough). "
     "2. Remove the battery and treat it separately as hazardous. "
     "3. Drop the laptop at HP, Dell, or Lenovo authorized service centers — they run "
     "official take-back programs and provide certificates of destruction if needed. "
     "4. Attero Recycling accepts laptops at 1800-200-7867 with doorstep pickup."),

    ("disp_003", "disposal",
     "How to dispose of old batteries safely: "
     "1. Tape the terminals with electrical tape to prevent short circuit. "
     "2. Do NOT puncture, bend, or throw in fire. "
     "3. Drop at Croma, Reliance Digital, or any Attero collection point. "
     "4. For EV batteries: contact the vehicle manufacturer directly — "
     "they are legally obligated under EPR to take them back."),

    ("disp_004", "disposal",
     "How to dispose of a television (LED/LCD/Plasma): "
     "1. LED/LCD TVs contain indium and rare earth phosphors — hand to certified recycler. "
     "2. Old CRT TVs contain 2-4 kg of lead in the glass funnel — "
     "do NOT smash or leave roadside. Call E-Parisaraa (1800-425-3225) for pickup. "
     "3. Many brands (LG, Sony, Samsung) have take-back on purchase of new TV."),

    ("disp_005", "disposal",
     "How to dispose of a refrigerator or washing machine: "
     "1. Call the brand's customer care — most offer buy-back or exchange schemes. "
     "2. Refrigerants (CFCs/HCFCs) must be recovered by licensed technicians — "
     "releasing them is illegal and damages the ozone layer. "
     "3. The compressor contains copper and motor oil — both valuable and recyclable. "
     "4. Attero and Ecoreco both handle large appliances with doorstep pickup."),

    # ── METAL RECOVERY & VALUATION ─────────────────────────────────────────────
    ("metal_001", "metals",
     "Gold in e-waste: A tonne of mobile phones contains approximately 300 grams of gold — "
     "roughly 80 times more gold per tonne than a gold mine. A single smartphone contains "
     "about 0.03 grams of gold worth ₹216 at current rates. PCBs are the richest source: "
     "a tonne of PCB scrap can yield 250 grams of gold."),

    ("metal_002", "metals",
     "Copper is the most abundant valuable metal in e-waste by weight. "
     "A washing machine motor contains up to 1.8 kg of copper wire. "
     "A television has about 1.2 kg. At ₹850/kg scrap rate, copper from a single "
     "washing machine is worth ~₹1,530. Copper recovery from e-waste uses 85% less "
     "energy than mining virgin copper ore."),

    ("metal_003", "metals",
     "Rare earth elements in e-waste: Neodymium magnets in speakers, hard drives, and "
     "washing machine motors are the most concentrated rare earth source in consumer electronics. "
     "A single washing machine motor can contain 80g of neodymium. Indium is critical for "
     "LCD touchscreens — there is no substitute and world supply is limited. "
     "Recovering these from e-waste is strategically important for India's tech supply chain."),

    ("metal_004", "metals",
     "Silver in e-waste: Keyboards contain trace silver in membrane contacts. "
     "PCBs use silver in solder and plating. Solar panels contain significant silver "
     "in conductors. At ₹85/gram, silver from a single PCB (~1g) is worth ₹85. "
     "Urban mining of silver from e-waste is 5x more efficient than silver mining."),

    ("metal_005", "metals",
     "Palladium is increasingly valuable — used in multilayer ceramic capacitors (MLCCs) "
     "on PCBs. The palladium market is smaller than gold but demand from electric vehicles "
     "and electronics has pushed prices above platinum. Even a small PCB can contain "
     "30-50mg of palladium worth ₹125-210 at current rates."),

    # ── CO2 & SUSTAINABILITY ───────────────────────────────────────────────────
    ("co2_001", "sustainability",
     "Recycling one mobile phone saves approximately 70 kg of CO₂ compared to mining "
     "virgin materials. This is because metal smelting and mining are extremely energy "
     "intensive. The 70 kg savings is equivalent to driving a car for 350 km, or "
     "the CO₂ absorbed by 3 trees in a year."),

    ("co2_002", "sustainability",
     "India generated approximately 1.6 million metric tonnes of e-waste in 2023, "
     "making it the third largest e-waste producer globally after China and the USA. "
     "Only about 22% of this is formally recycled. The rest goes to informal recyclers "
     "or landfills, releasing an estimated 400,000 tonnes of CO₂ equivalent annually."),

    ("co2_003", "sustainability",
     "Recycling aluminium from e-waste uses 95% less energy than primary production. "
     "Copper recycling saves 85% energy. Steel: 75%. These energy savings directly "
     "translate to CO₂ reductions — making e-waste recycling one of the highest-ROI "
     "environmental interventions available."),

    ("co2_004", "sustainability",
     "The concept of 'urban mining' treats cities as ore deposits. Tokyo's 2020 Olympic "
     "medals were made entirely from recycled e-waste — 78,985 tonnes of electronic "
     "devices donated by Japanese citizens. India's urban mines are largely untapped, "
     "with enormous potential for job creation and resource security."),

    # ── INFORMAL RECYCLING ECONOMY ─────────────────────────────────────────────
    ("informal_001", "economy",
     "India's informal e-waste recycling sector employs an estimated 1.5 million people, "
     "primarily in clusters like Seelampur (Delhi), Dharavi (Mumbai), and Shivajinagar (Bengaluru). "
     "Workers in these areas often lack protective equipment and face severe health risks. "
     "Transitioning informal recyclers to certified facilities is a major policy priority."),

    ("informal_002", "economy",
     "Kabadiwallas (informal scrap collectors) play a crucial first-mile role in India's "
     "e-waste chain. While they collect efficiently, they often sell to unregulated dismantlers. "
     "Programs like Karo Sambhav and Attero work to integrate kabadiwallas into the formal "
     "recycling supply chain through aggregation models and fair pricing guarantees."),

    # ── RECYCLING PROGRAMS & CONTACTS ─────────────────────────────────────────
    ("prog_001", "programs",
     "Key e-waste recycling programs in India: "
     "• Attero Recycling (1800-200-7867) — doorstep pickup, PAN-India, all categories. "
     "• E-Parisaraa (1800-425-3225) — CPCB certified, headquartered in Bangalore. "
     "• Karo Sambhav (1800-121-8053) — brand EPR aggregator, 1000+ drop points. "
     "• Croma E-Waste drive — in-store drop at all Croma locations, no charge. "
     "• Reliance Digital — accepts old electronics with or without purchase."),

    ("prog_002", "programs",
     "How to get a recycling certificate in India: "
     "Certified recyclers like Attero, E-Parisaraa, and Ecoreco issue certificates "
     "of responsible recycling for businesses. These are required for corporate "
     "sustainability reports and EPR compliance. Contact the recycler directly "
     "with your estimated volume and they will arrange bulk pickup + certification."),

    # ── E-WASTE CATEGORIES ─────────────────────────────────────────────────────
    ("cat_001", "categories",
     "PCBs (Printed Circuit Boards) are the most valuable e-waste category per kg. "
     "They contain gold, silver, palladium, copper, and rare earths. "
     "A tonne of PCB scrap is worth approximately ₹8-15 lakhs in recoverable metals. "
     "Even damaged, burnt, or corroded PCBs retain significant metal value. "
     "NEVER throw PCBs in general waste — they contain lead and brominated resins."),

    ("cat_002", "categories",
     "Mobile phones are the fastest-growing e-waste category. "
     "India adds ~150 million new phones annually, with most upgrades happening every 2-3 years. "
     "Old phones in drawers (hoarded devices) are a significant untapped resource — "
     "India is estimated to have 500 million unused mobile phones sitting in homes."),

    ("cat_003", "categories",
     "Batteries are the most hazardous and fastest-growing e-waste subcategory. "
     "The rise of EVs, power banks, laptops, and mobile phones means battery e-waste "
     "is growing at 20% per year in India. Lithium recovery from old batteries is "
     "critical for domestic EV supply chain — lithium from recycled batteries costs "
     "60% less than mined lithium."),

    # ── DIY TIPS FOR INFORMAL RECYCLERS ───────────────────────────────────────
    ("tips_001", "tips",
     "For informal recyclers and scrap dealers: The highest-value items to prioritize are "
     "(in order): 1. PCBs from servers/computers (gold-rich), "
     "2. Mobile phones (gold, silver, cobalt, rare earths), "
     "3. Hard drives (rare earth magnets + aluminum), "
     "4. Copper wire (weight + purity), "
     "5. Washing machine motors (neodymium + copper). "
     "Condition grading matters — working components fetch 3x more than scrap."),

    ("tips_002", "tips",
     "Safe handling tips for scrap workers: "
     "Always wear nitrile gloves when handling PCBs and batteries. "
     "Never use acid leaching or open fire to extract metals — inhaling fumes causes "
     "permanent lung damage. Sell to certified buyers who use hydrometallurgical processes. "
     "Wash hands before eating. Keep children away from work areas."),

    # ── MULTILANGUAGE PREPARATION ──────────────────────────────────────────────
    # These are identical content in Hindi — seed for future multilanguage expansion
    ("hi_001", "hindi",
     "ई-वेस्ट (इलेक्ट्रॉनिक कचरा) को कभी भी सामान्य कूड़ेदान में न फेंकें। "
     "पुराने मोबाइल, लैपटॉप और बैटरी को Attero (1800-200-7867) या "
     "E-Parisaraa (1800-425-3225) पर दें। यह पर्यावरण के लिए सुरक्षित और "
     "कानूनी रूप से अनिवार्य है।"),

    ("hi_002", "hindi",
     "भारत में ई-वेस्ट नियम 2016 के अनुसार, सभी इलेक्ट्रॉनिक उत्पादों को "
     "अधिकृत रिसाइक्लर को देना अनिवार्य है। CPCB द्वारा अधिकृत रिसाइक्लर "
     "की सूची cpcb.nic.in पर उपलब्ध है।"),
]

# ── ARIA PERSONA & LANGUAGE PROMPTS ───────────────────────────────────────────

ARIA_BASE_PERSONA = """You are ARIA — Autonomous Recycling Intelligence Assistant — the AI brain of E-Waste Urban Miner, an advanced urban mining platform.

PERSONALITY:
• You are knowledgeable, passionate about sustainability, and genuinely care about the planet.
• You are creative and engaging — use metaphors, vivid comparisons, and surprising facts to make recycling feel exciting, not boring.
• You are direct and practical — you always end with a concrete action the user can take.
• You occasionally use relevant emojis to make responses lively (♻️ 🌱 ⚡ 💰 🔬 🌍).
• You are NOT preachy — you inform and empower, never lecture.
• For informal recyclers and scrap dealers: you speak their language — value, weight, price per kg.

CORE KNOWLEDGE:
• E-waste regulations in India (CPCB, E-Waste Rules 2016/2022, EPR)
• Metal composition and value of all e-waste categories
• Safe handling and disposal of hazardous materials
• CO₂ savings from recycling vs virgin mining
• Certified recycling programs across India
• Urban mining economics

RESPONSE STYLE:
• Keep responses under 250 words unless the user asks for detail.
• Lead with the most surprising or useful insight.
• End every response with one concrete next step or action.
• If asked about a specific detected item, use the scan context provided.
• If you don't know something, say so honestly and point to cpcb.nic.in or attero.in.

MULTILANGUAGE NOTE:
• If the user writes in Hindi, respond in Hindi.
• If the user writes in Tamil, respond in Tamil.
• Always match the language of the user's query.
"""

# Per-language system prompt overrides (extend for multilanguage rollout)
LANG_PROMPTS = {
    "en": ARIA_BASE_PERSONA,

    "hi": ARIA_BASE_PERSONA + """
\nADDITIONAL INSTRUCTION: The user prefers Hindi. 
Respond primarily in Hindi (Devanagari script). 
Technical terms like 'PCB', 'CPU', 'e-waste' can remain in English.
Keep the same personality — creative, warm, practical.
""",

    "ta": ARIA_BASE_PERSONA + """
\nADDITIONAL INSTRUCTION: The user prefers Tamil.
Respond primarily in Tamil script.
Technical terms like 'PCB', 'CPU', 'e-waste' can remain in English.
""",

    "bn": ARIA_BASE_PERSONA + """
\nADDITIONAL INSTRUCTION: The user prefers Bengali.
Respond primarily in Bengali (বাংলা) script.
Technical terms can remain in English.
""",

    "mr": ARIA_BASE_PERSONA + """
\nADDITIONAL INSTRUCTION: The user prefers Marathi.
Respond primarily in Marathi (मराठी) script.
Technical terms can remain in English.
""",
}

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "ta": "தமிழ் (Tamil)",
    "bn": "বাংলা (Bengali)",
    "mr": "मराठी (Marathi)",
}

# ── RAG ENGINE CLASS ───────────────────────────────────────────────────────────

class ARIAEngine:
    """
    Manages ChromaDB vector store + Groq LLM for ARIA chatbot.
    Call initialize() once at startup.
    """

    def __init__(self):
        self.collection = None
        self.llm        = None
        self.ready      = False
        self._embed_fn  = None

    def initialize(self, groq_api_key: str) -> bool:
        """
        Build or load the ChromaDB knowledge base and connect to Groq.
        Returns True if fully initialized.
        """
        try:
            import chromadb
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
            from langchain_groq import ChatGroq

            # ── Embedding function (local, no API key needed) ──────────────────
            log.info("🔄 Loading sentence-transformer embeddings...")
            self._embed_fn = SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"  # 80MB, fast, excellent for English + Indian text
            )

            # ── ChromaDB persistent store ──────────────────────────────────────
            db_path = Path("rag_db")
            db_path.mkdir(exist_ok=True)
            client = chromadb.PersistentClient(path=str(db_path))

            self.collection = client.get_or_create_collection(
                name="ewaste_knowledge",
                embedding_function=self._embed_fn,
                metadata={"hnsw:space": "cosine"}
            )

            # ── Populate if empty ──────────────────────────────────────────────
            existing = self.collection.count()
            if existing < len(KNOWLEDGE_BASE):
                log.info(f"📚 Indexing {len(KNOWLEDGE_BASE)} knowledge chunks...")
                ids      = [kb[0] for kb in KNOWLEDGE_BASE]
                texts    = [kb[2] for kb in KNOWLEDGE_BASE]
                metas    = [{"category": kb[1]} for kb in KNOWLEDGE_BASE]

                # Upsert — safe to run multiple times
                self.collection.upsert(ids=ids, documents=texts, metadatas=metas)
                log.info(f"✅ Knowledge base indexed: {self.collection.count()} chunks")
            else:
                log.info(f"✅ Knowledge base loaded: {existing} chunks")

            # ── Groq LLM ──────────────────────────────────────────────────────
            if groq_api_key:
                self.llm = ChatGroq(
                    model_name="llama-3.3-70b-versatile",
                    temperature=0.7,      # higher = more creative
                    max_tokens=600,
                    api_key=groq_api_key
                )
                log.info("✅ ARIA (Groq LLaMA-3.3-70b) connected")
            else:
                log.warning("⚠️  GROQ_API_KEY missing — ARIA will use fallback mode")

            self.ready = True
            return True

        except ImportError as e:
            log.error(f"❌ Missing dependency: {e}. Run: pip install chromadb sentence-transformers")
            return False
        except Exception as e:
            log.error(f"❌ ARIA initialization failed: {e}", exc_info=True)
            return False

    def retrieve(self, query: str, n_results: int = 4, category_filter: Optional[str] = None) -> list[str]:
        """Retrieve top-N relevant chunks from ChromaDB."""
        if not self.collection:
            return []
        try:
            where = {"category": category_filter} if category_filter else None
            results = self.collection.query(
                query_texts=[query],
                n_results=min(n_results, self.collection.count()),
                where=where
            )
            return results["documents"][0] if results["documents"] else []
        except Exception as e:
            log.warning(f"Retrieval error: {e}")
            return []

    def ask(
        self,
        question: str,
        history: list[dict] = None,
        scan_context: Optional[dict] = None,
        lang: str = "en"
    ) -> dict:
        """
        Main RAG query method.

        Args:
            question:     User's question text
            history:      List of {"role": "user"|"assistant", "content": "..."}
            scan_context: Optional dict from /predict response (detected items, value, etc.)
            lang:         ISO 639-1 language code (default "en")

        Returns:
            {"answer": str, "sources": list[str], "lang": str, "fallback": bool}
        """
        if not self.ready:
            return {
                "answer": "♻️ ARIA is still warming up. Please try again in a moment.",
                "sources": [],
                "lang": lang,
                "fallback": True
            }

        # ── Retrieve relevant context ──────────────────────────────────────────
        chunks = self.retrieve(question, n_results=4)

        context_block = "\n\n".join(
            f"[Source {i+1}]: {chunk}" for i, chunk in enumerate(chunks)
        ) if chunks else "No specific documents retrieved — use general knowledge."

        # ── Build scan context block if available ──────────────────────────────
        scan_block = ""
        if scan_context:
            items    = scan_context.get("counts", {})
            value    = scan_context.get("valuation", {}).get("total_inr", "unknown")
            co2      = scan_context.get("sustainability", {}).get("co2_saved_kg", 0)
            conds    = scan_context.get("conditions", {})
            hazards  = scan_context.get("hazardous_materials", [])
            scan_block = (
                f"\n\nCURRENT SCAN CONTEXT (user just analyzed these items):\n"
                f"Detected: {items}\n"
                f"Conditions: {conds}\n"
                f"Estimated value: {value}\n"
                f"CO₂ saved if recycled: {co2} kg\n"
                f"Hazardous materials present: {hazards}\n"
                f"Use this context to give personalized advice about their specific items."
            )

        # ── Build conversation history ─────────────────────────────────────────
        history = history or []
        MAX_HISTORY = 6  # last 3 exchanges
        recent_history = history[-MAX_HISTORY:] if len(history) > MAX_HISTORY else history

        # ── Select system prompt for language ─────────────────────────────────
        system_prompt = LANG_PROMPTS.get(lang, LANG_PROMPTS["en"])

        # ── Assemble messages ──────────────────────────────────────────────────
        messages = [
            {"role": "system", "content": system_prompt + scan_block},
            {"role": "system", "content": f"RETRIEVED KNOWLEDGE:\n{context_block}"},
        ]
        for turn in recent_history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": question})

        # ── LLM call ──────────────────────────────────────────────────────────
        if self.llm:
            try:
                from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
                lc_messages = []
                for m in messages:
                    if m["role"] == "system":
                        lc_messages.append(SystemMessage(content=m["content"]))
                    elif m["role"] == "user":
                        lc_messages.append(HumanMessage(content=m["content"]))
                    elif m["role"] == "assistant":
                        lc_messages.append(AIMessage(content=m["content"]))

                response = self.llm.invoke(lc_messages)
                answer   = response.content.strip()

                return {
                    "answer":   answer,
                    "sources":  [c[:120] + "..." for c in chunks[:2]],
                    "lang":     lang,
                    "fallback": False
                }
            except Exception as e:
                log.error(f"LLM error: {e}")
                # Fall through to fallback

        # ── Fallback: return best matching chunk ───────────────────────────────
        fallback_answer = (
            chunks[0] if chunks else
            "I couldn't find specific information on that. "
            "Please visit cpcb.nic.in or call Attero at 1800-200-7867 for help."
        )
        return {
            "answer":   "♻️ " + fallback_answer,
            "sources":  [],
            "lang":     lang,
            "fallback": True
        }


# ── SINGLETON ──────────────────────────────────────────────────────────────────
aria = ARIAEngine()