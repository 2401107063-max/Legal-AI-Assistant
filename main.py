from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import requests
import redis
import json
import uuid

from retriever import retrieve_text_with_sources   # BUG 1+5 FIX: use source-aware retriever
from prompt import legal_prompt                     # BUG 1 FIX: import prompt.py

# ===================== CONFIG =====================
OLLAMA_URL = "http://localhost:11434/api/generate"
REDIS_URL = "redis://localhost:6379/0"
SESSION_EXPIRY = 60 * 60 * 24  # 24 hours

# ===================== APP =====================
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===================== REDIS =====================
rdb = redis.Redis.from_url(REDIS_URL, decode_responses=True)

# ===================== MODELS =====================
class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str

# ===================== SESSION STATE =====================
def default_state(session_id: str):
    return {
        "session_id": session_id,
        "current_topic": None,
        "intent": None,
        "pending_action": None,
        "awaiting_confirmation": False,
        "procedure": None,
        "procedure_step": None,
        "collected_data": {},
        "history": []
    }

def load_state(session_id: str):
    data = rdb.get(f"session:{session_id}")
    if not data:
        state = default_state(session_id)
        save_state(state)
        return state
    return json.loads(data)

def save_state(state: dict):
    rdb.setex(
        f"session:{state['session_id']}",
        SESSION_EXPIRY,
        json.dumps(state)
    )

# ===================== INTENT DETECTION =====================
# BUG 3 FIX: Massively expanded legal keyword list
def detect_intent(user_input: str) -> str:
    t = user_input.lower().strip()

    if t in ["yes", "yeah", "ok", "sure", "proceed"]:
        return "CONFIRMATION"

    legal_words = [
        "act", "law", "section", "ipc", "crpc", "cpc",
        "rights", "punishment", "offence",
        "harassment", "tenant", "landlord", "dowry",
        "penalty", "property", "contract", "bail", "fir",
        "court", "sue", "complaint", "divorce", "inheritance",
        "consumer", "eviction", "rent", "deed", "cheated", "fraud",
        "salary", "employer", "theft", "assault", "stolen", "police",
        "murder", "arrest", "custody", "petition", "affidavit",
        "legal notice", "injunction", "damages", "compensation",
        "negligence", "defamation", "trespass", "will", "nominee",
        "succession", "registration", "stamp duty", "mortgage", "lease"
    ]
    if any(w in t for w in legal_words):
        return "LAW_EXPLANATION"

    return "GENERAL_CHAT"

# ===================== PROCEDURE DEFINITIONS =====================
# BUG 4 FIX: Added consumer_complaint and police_complaint
PROCEDURES = {
    "fir_dowry": {
        "link": "https://www.digitalpolicecitizenservices.gov.in/",
        "fields": [
            ("victim_name", "What is the victim's name?"),
            ("accused", "Who is the accused?"),
            ("place", "Where did the incident occur?"),
            ("date", "On which date?"),
            ("details", "Briefly describe the incident.")
        ]
    },
    "consumer_complaint": {
        "link": "https://consumerhelpline.gov.in/",
        "fields": [
            ("name", "Your full name?"),
            ("company", "Which company or seller is this complaint against?"),
            ("amount", "How much amount was paid?"),
            ("purchase_date", "When was the purchase made?"),
            ("issue", "What went wrong? Describe the issue briefly.")
        ]
    },
    "police_complaint": {
        "link": "https://www.digitalpolicecitizenservices.gov.in/",
        "fields": [
            ("complainant_name", "Your full name?"),
            ("incident_type", "What type of incident? (e.g., theft, assault, fraud)"),
            ("place", "Where did the incident occur?"),
            ("date", "On which date and time?"),
            ("accused_description", "Can you describe the accused (if known)?"),
            ("details", "Describe the incident in detail.")
        ]
    }
}

# ===================== LLM CALL =====================
# BUG 2 FIX: Now accepts and injects conversation history into the prompt
def call_llm(prompt: str, history: list = []) -> str | None:
    try:
        hist_text = ""
        for msg in history[-8:]:  # last 4 exchanges
            role = "User" if msg["role"] == "user" else "Assistant"
            hist_text += f"{role}: {msg['content']}\n"

        full_prompt = hist_text + "\n" + prompt if hist_text else prompt

        res = requests.post(
            OLLAMA_URL,
            json={"model": "llama3", "prompt": full_prompt, "stream": False},
            timeout=180
        )
        response = res.json().get("response", "").strip()
        return response if response else None
    except requests.exceptions.RequestException:
        return None

# ===================== PENDING ACTION DETECTION =====================
def detect_pending_action(user_input: str):
    t = user_input.lower()
    if "dowry" in t or "498a" in t or "domestic violence" in t:
        return "FIR_DOWRY"
    if "consumer" in t or "refund" in t or "cheated" in t or "product" in t:
        return "CONSUMER_COMPLAINT"
    if "theft" in t or "stolen" in t or "assault" in t or "robbery" in t:
        return "POLICE_COMPLAINT"
    return None

# ===================== CORE CHAT =====================
def chat_logic(session_id: str, user_input: str):
    state = load_state(session_id)
    state["history"].append({"role": "user", "content": user_input})

    intent = detect_intent(user_input)
    state["intent"] = intent

    # ===== CONFIRMATION HANDLING =====
    if state["awaiting_confirmation"] and intent == "CONFIRMATION":
        state["awaiting_confirmation"] = False

        action_to_proc = {
            "FIR_DOWRY": "fir_dowry",
            "CONSUMER_COMPLAINT": "consumer_complaint",
            "POLICE_COMPLAINT": "police_complaint"
        }
        proc_key = action_to_proc.get(state["pending_action"])

        if proc_key and proc_key in PROCEDURES:
            state["procedure"] = proc_key
            state["procedure_step"] = 0
            state["collected_data"] = {}
            save_state(state)
            return PROCEDURES[proc_key]["fields"][0][1]

        state["pending_action"] = None
        save_state(state)
        return "Okay. Let me know if you need anything else."

    # ===== PROCEDURE FLOW =====
    if state["procedure"]:
        proc = PROCEDURES[state["procedure"]]
        step = state["procedure_step"]
        field = proc["fields"][step][0]

        state["collected_data"][field] = user_input
        state["procedure_step"] += 1

        if state["procedure_step"] < len(proc["fields"]):
            save_state(state)
            return proc["fields"][state["procedure_step"]][1]

        summary = "Here is the information collected:\n\n"
        for k, v in state["collected_data"].items():
            summary += f"- {k.replace('_',' ').title()}: {v}\n"
        summary += f"\nYou can file your complaint here:\n{proc['link']}"
        summary += "\n\n⚠️ *This is a research prototype. Please consult a qualified advocate.*"

        state["procedure"] = None
        state["procedure_step"] = None
        state["collected_data"] = {}
        save_state(state)
        return summary

    # ===== LAW EXPLANATION =====
    if intent == "LAW_EXPLANATION":
        state["current_topic"] = user_input

        # BUG 5 FIX: get context AND sources
        context, sources = retrieve_text_with_sources(user_input)

        # BUG 1 FIX: use legal_prompt from prompt.py
        # BUG 6 FIX: increased limit from 2000 to 3500
        prompt = legal_prompt(context[:3500], user_input)

        # BUG 2 FIX: pass history
        answer = call_llm(prompt, history=state["history"])

        if not answer:
            answer = call_llm(user_input, history=state["history"])

        # BUG 5 FIX: show sources to user
        source_note = ""
        if sources:
            source_note = "\n\n📚 *Sources: " + ", ".join(sources) + "*"

        pending = detect_pending_action(user_input)
        if pending:
            state["pending_action"] = pending
            state["awaiting_confirmation"] = True
            follow_up = "\n\nWould you like help filing a formal complaint for this?"
        else:
            state["pending_action"] = None
            state["awaiting_confirmation"] = False
            follow_up = ""

        final_reply = (answer or "I could not generate a response.") + source_note + follow_up
        state["history"].append({"role": "assistant", "content": final_reply})
        save_state(state)
        return final_reply

    # ===== GENERAL CHAT =====
    reply = call_llm(user_input, history=state["history"])
    final_reply = reply or "How can I assist you?"
    state["history"].append({"role": "assistant", "content": final_reply})
    save_state(state)
    return final_reply

# ===================== API =====================
@app.post("/chat")
def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    reply = chat_logic(session_id, req.message)
    return {
        "session_id": session_id,
        "reply": reply
    }
