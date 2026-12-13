import json
import os
import re
import threading
import time
import urllib.request
from datetime import date

import requests
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response as FastAPIResponse
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from sqlalchemy import func
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.orm import Session

from auth import (
    ADMIN_EMAILS,
    create_access_token,
    get_current_user,
    get_optional_user,
    hash_password,
    verify_password,
)
from admin_api import router as admin_router
from credits import (
    CREDIT_FEATURE,
    PLAN_CREDITS,
    consume_chat_credit,
    credit_status,
    get_user_plan,
    refund_chat_credit,
    set_user_plan,
)
from catalog import (
    APINEX_API_KEYS,
    APINEX_BASE_URL,
    DEFAULT_MODEL_ID,
    MODEL_CATALOG,
    get_model_flags,
)
from database import (
    Conversation,
    Message,
    UsageLog,
    User,
    db_snapshot,
    engine,
    get_db,
    init_db,
    warm_db,
)

# =====================================================================
# Cấu hình từ biến môi trường (KHÔNG hardcode key)
# =====================================================================

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Ten ngon ngu cho prompt (14 ngon ngu giao dien + them cho cac quoc gia
# chon trong form dang ky). Khop voi LANG_NAMES_UI ben frontend.
LANG_NAMES = {
    "en": "English", "vi": "Vietnamese", "es": "Spanish", "fr": "French",
    "de": "German", "pt": "Portuguese", "it": "Italian", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean", 
"id": "Indonesian", "th": "Thai",
    "hi": "Hindi", "ar": "Arabic", "ru": "Russian", "uk": "Ukrainian",
    "nl": "Dutch", "pl": "Polish", "ro": "Romanian", "bg": "Bulgarian",
    "tr": "Turkish", "da": "Danish", "is": "Icelandic",
}
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
OPENROUTER_TTS_KEY = os.environ.get("OPENROUTER_TTS_KEY", "")

app = FastAPI(title="INTELIGENT Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(admin_router)


# =====================================================================
# LOI KHONG MONG DOI — tra JSON + header CORS cho MOI loi
# =============================
========================================
# Ly do: khi endpoint nem loi (vd Neon cat SSL connection giua chung), FastAPI
# tra 500 KHONG co header CORS -> trinh duyet bao "Failed to fetch" nguoi dung
# khong thay thong bao loi that. Bay gio moi loi deu co JSON + CORS.
@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception):
    origin = request.headers.get("origin")
    headers = {"Cache-Control": 
"no-store"}
    if origin:
        headers["Access-Control-Allow-Origin"] = origin
        headers["Access-Control-Allow-Credentials"] = "true"
        headers["Vary"] = "Origin"
    db_error = isinstance(exc, (OperationalError, DBAPIError))
    detail = (
        "Lỗi cơ sở dữ liệu tạm thời, hãy thử lại sau vài giây."
        if db_error
        else "Lỗi máy chủ tạm thời, hãy thử lại sau vài giây."
    )
    return JSONResponse(
        {
            "error": detail,
            "retryable": True,
            # Giup canh loi ngay ma khong can mo Render Logs
            "detail": f"{type(exc).__name__}: {str(exc)[:200]}",
        },
        status_code=503,
        headers=headers,
    )


@app.middleware("http")
async def retry_db_once(request: Request, call_next):
    """Neon hay cat connection SSL giua chung -> thu lai 1 lan voi connection moi.

    KHONG thu lai khi da goi model (tranh goi AI 2 lan / tru 2 luot).
    """
    try:
        return await call_next(request)
    except (OperationalError, DBAPIError):
        if getattr(request.state, "provider_called", False):
            raise
        try:
            engine.dispose()  # xoa het connection cu trong pool, mo connection moi
        except Exception:
            pass
        return await call_next(request)


# =====================================================================
# KEEP-ALIVE — giu cho API khong bao gio "bi chet im lang"
# =====================================================================
# Render Free: instance bi NGU sau ~15 phut khong co request nao vao ->
#   request dau tien cua nguoi dung bi tre 30-60 giay hoac fail
#   (bot Zalo / Web app bao "Failed to fetch").
# Neon (goi free): TAT compute sau ~5 phut idle -> query dau tien cham 1-2 giay.
# Thread nay moi ~4 phut: (1) mo san connection Neon, (2) tu ping chinh minh
# qua HTTP de Render thay co traffic nen khong ngu.
KEEP_ALIVE_SECONDS = int(os.environ.get("KEEP_ALIVE_SECONDS", "240"))
PUBLIC_API_URL = os.environ.get(
    "PUBLIC_API_URL", "https://ai-api-1-8ca5.onrender.com"
).strip().rstrip("/")
_STARTED_AT = time.time()


def _keep_alive_loop():
    while True:
        time.sleep(KEEP_ALIVE_SECONDS)
        try:
            warm_db()  # giu connection pool + Neon compute "nong"
        except Exception:
            pass
        try:
            urllib.request.urlopen(PUBLIC_API_URL + "/api/warmup", timeout=15).read()
        except Exception:
            pass


@app.on_event("startup")
def on_startup():
    init_db()
    threading.Thread(target=_keep_alive_loop, daemon=True).start()


# =====================================================================
# Gọi model chat theo model_id trong MODEL_CATALOG
# =====================================================================
def call_chat_model(model_id: str, 
messages: list, temperature: float = 0.7, max_tokens: int = 4096):
    entry = MODEL_CATALOG.get(model_id)
    if not entry:
        raise ValueError(f"Model '{model_id}' không tồn tại.")
    if not entry["keys"]:
        raise ValueError(f"Server chưa cấu hình key cho model '{entry['label']}'.")

    body = {
        "model": entry["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    # Một số model cần tham số extra (vd: DeepSeek reasoning trên NVIDIA)
    if "extra_body" in entry:
        body.update(entry["extra_body"])

    last_error = None
    # Tong thoi gian toi da cho provider (ke ca khi thu nhieu key) -
    # de API luon tra loi trong khoang 60s, khong treo request cua nguoi dung
    deadline = time.perf_counter() + 60
    for key in entry["keys"]:
        remaining = deadline - 
time.perf_counter()
        if remaining <= 3:
            break
        try:
            resp = requests.post(
                entry["url"],
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body,
                timeout=max(5, min(45, int(remaining))),
            )
            resp.raise_for_status()
            data = resp.json()
            message = data["choices"][0]["message"]
            content = 
message.get("content") or ""
            # DeepSeek reasoning trả phần suy luận riêng — lấy content câu trả lời cuối
            if not content:
                reasoning = message.get("reasoning") or message.get("reasoning_content")
                if reasoning:
                    content = "(Model đang suy luận nhưng chưa kịp trả lời — thử tăng max_tokens)"
            return content
        except requests.exceptions.HTTPError as e:
            last_error = e
            if e.response is not None and 
e.response.status_code in (401, 429):
                continue  # key này hết hạn mức hoặc sai -> thử key kế tiếp
            raise
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            # Provider treo / mat ket noi -> thu key ke tiep thay vi treo ca yeu
            last_error = e
            continue
    raise last_error


def extract_openai_style_error(e: requests.exceptions.HTTPError) -> 
str:
    try:
        return e.response.json().get("error", {}).get("message", "")
    except Exception:
        return ""


def save_turn(db: Session, user: User, conversation_id, tab: str, user_text: str, assistant_text: str):
    """Lưu 1 lượt hỏi-đáp vào DB nếu người dùng đã đăng nhập. Trả về conversation_id."""
    conv = None
    if conversation_id:
        conv = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id, Conversation.user_id == user.id)
            .first()
        )
    if not conv:
        title = user_text.strip()[:60] or "Cuộc trò chuyện mới"
        conv = Conversation(user_id=user.id, tab=tab, title=title)
        db.add(conv)
        db.commit()
        db.refresh(conv)

    db.add(Message(conversation_id=conv.id, role="user", 
content=user_text))
    db.add(Message(conversation_id=conv.id, role="assistant", content=assistant_text))
    db.commit()
    return conv.id


# =====================================================================
# AUTH
# =====================================================================
@app.post("/api/auth/register")
async def register(request: Request, db: Session = Depends(get_db)):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ (cần JSON)."}, status_code=400)

    email = body.get("email", "").strip().lower()
    password = body.get("password", "")
    full_name = str(body.get("name", "") or "").strip()[:120]
    age = body.get("age", None)
    try:
        age = int(age) if age not in 
(None, "", "null") else None
    except (TypeError, ValueError):
        age = None
    if age is not None and (age < 1 or age > 120):
        age = None
    country = str(body.get("country", "") or "").strip()[:80]
    language = str(body.get("language", "") or "").strip()[:8] or "vi"

    if not EMAIL_RE.match(email):
        return JSONResponse({"error": "Email không hợp lệ."}, status_code=400)
    if len(password) < 6:
        return JSONResponse({"error": "Mật khẩu phải có ít nhất 6 ký tự."}, status_code=400)

    if db.query(User).filter(User.email == email).first():
        return JSONResponse({"error": "Email này đã được đăng ký."}, status_code=409)

    user = User(
        email=email,
        password_hash=hash_password(password),
        full_name=full_name,
        age=age,
        country=country,
        language=language,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id)
    return {
        "token": token,
        "email": user.email,
        "name": user.full_name,
        "age": user.age,
        "country": user.country,
        "language": user.language,
    }


@app.post("/api/auth/login")
async def login(request: Request, db: Session = Depends(get_db)):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ (cần JSON)."}, status_code=400)

    email = body.get("email", "").strip().lower()
    password = body.get("password", "")

    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(password, user.password_hash):
        return JSONResponse({"error": "Email hoặc mật khẩu không đúng."}, status_code=401)

    token = create_access_token(user.id)
    return {
        "token": token,
        "email": user.email,
        "name": getattr(user, "full_name", "") or "",
        "age": getattr(user, "age", None),
        "country": getattr(user, "country", "") or "",
        "language": getattr(user, "language", None) or "vi",
    }


@app.post("/api/auth/google")
async def google_login(request: Request, db: Session = Depends(get_db)):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ (cần JSON)."}, status_code=400)

    credential = body.get("credential", "")
    if not credential:
        return JSONResponse({"error": "Thiếu 'credential' (Google ID 
token)."}, status_code=400)

    if not GOOGLE_CLIENT_ID:
        return JSONResponse({"error": "Server chưa cấu hình GOOGLE_CLIENT_ID."}, status_code=400)

    try:
        payload = google_id_token.verify_oauth2_token(
            credential, google_requests.Request(), GOOGLE_CLIENT_ID
        )

        email = payload.get("email", "").strip().lower()
        if not email:
            return JSONResponse({"error": "Không lấy được email từ tài khoản Google."}, status_code=400)

        user = db.query(User).filter(User.email == email).first()
        if not user:
            user = User(email=email, password_hash=None)
            db.add(user)
            db.commit()
            db.refresh(user)

        token = create_access_token(user.id)
        return {"token": token, "email": user.email}

    except ValueError as e:
        return JSONResponse({"error": f"Xác thực Google thất bại: {str(e)}"}, status_code=401)
    except Exception as e:
        return JSONResponse({"error": f"Lỗi máy chủ khi đăng nhập Google: {str(e)}"}, status_code=500)


@app.get("/api/auth/me")
async def me(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    credits = credit_status(db, user)
    return {
        "email": user.email,
        "name": getattr(user, "full_name", "") or "",
        "age": getattr(user, "age", None),
        "country": getattr(user, "country", "") or "",
        "language": getattr(user, "language", None) or "vi",
        "plan": credits["plan"],
        "is_admin": bool(getattr(user, "is_admin", False)),
        "credits": credits,
        "settings": json.loads(user.settings_json or "{}"),
    }


@app.get("/api/credits")
async def get_credits(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return credit_status(db, user)


# =====================================================================
# MODELS (danh sách model cho ô chọn trên giao diện)
# =====================================================================
@app.get("/api/models")
async def list_models(db: Session = Depends(get_db)):
    """Chi tra ve model dang duoc admin BAT (model bi tat khong hien cho nguoi dung)."""
    flags = get_model_flags(db)
    return [
        {"id": model_id, "label": entry["label"], "available": bool(entry["keys"])}
        for model_id, entry in MODEL_CATALOG.items()
        if flags.get(model_id, True)
    ]


# ===========================================================
==========
# CONVERSATIONS (lịch sử trò chuyện)
# =====================================================================
@app.get("/api/conversations")
async def list_conversations(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    convs = (
        db.query(Conversation)
        .filter(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .limit(50)
        .all()
    )
    return [
        {"id": c.id, "title": c.title, "tab": c.tab, "updated_at": c.updated_at.isoformat()}
        for c in convs
    ]


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conversation_id, Conversation.user_id == user.id)
        .first()
    )
    if not conv:
        return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)

    return {
        "id": conv.id,
        "title": conv.title,
        "tab": conv.tab,
        "messages": [{"role": m.role, "content": m.content} for m in conv.messages],
    }


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conversation_id, Conversation.user_id == user.id)
        .first()
    )
    if not conv:
        return JSONResponse({"error": 
"Không tìm thấy cuộc trò chuyện."}, status_code=404)
    db.delete(conv)
    db.commit()
    return {"ok": True}


# =====================================================================
# SETTINGS
# =====================================================================
@app.get("/api/settings")
async def get_settings(user: User = Depends(get_current_user)):
    return 
json.loads(user.settings_json or "{}")


@app.put("/api/settings")
async def update_settings(
    request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ (cần JSON)."}, status_code=400)

    current = json.loads(user.settings_json or "{}")
    current.update(body)
    user.settings_json = json.dumps(current)
    # Luu ngon ngu vao cot rieng de dung cho /api/auth/me va lan dang nhap sau
    lang = body.get("language")
    if lang:
        lang = str(lang).strip()[:8]
        if lang:
            user.language = lang
    db.add(user)
    db.commit()
    return current


# ===========================================================
==========
# CHAT (có chọn model)
# =====================================================================
@app.post("/api/chat")
async def chat(
    request: Request,
    user=Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ (cần JSON)."}, status_code=400)

    message = body.get("message", "").strip()
    history = body.get("history", [])
    conversation_id = body.get("conversation_id")
    model_id = body.get("model_id", DEFAULT_MODEL_ID)

    if not message:
        return JSONResponse({"error": "Thiếu 'message'."}, status_code=400)

    language = str(body.get("language", "") or "").strip()[:8]
    if language and language != 
"auto":
        lang_name = LANG_NAMES.get(language, language)
        history = [{"role": "system", "content": f"Always answer in {lang_name}. If the user writes in another language, still reply in {lang_name}."}] + list(history or [])

    if model_id not in MODEL_CATALOG:
        return JSONResponse({"error": f"Model '{model_id}' không hợp lệ."}, status_code=400)

    if not get_model_flags(db).get(model_id, 
True):
        return JSONResponse(
            {"error": "Model này đang tạm thời không khả dụng. Vui lòng chọn model khác."},
            status_code=400,
        )

    if user is not None and getattr(user, "is_blocked", False):
        return JSONResponse(
            {"error": "Tài khoản của bạn đang bị khoá. Liên hệ quản trị viên nếu cần hỗ trợ."},
            status_code=403,
        )

    usage_error, credit_log = 
consume_chat_credit(db, user)
    if usage_error:
        status = 403 if (user is not None and getattr(user, "is_blocked", False)) else 429
        return JSONResponse({"error": usage_error, "credits": credit_status(db, user)}, status_code=status)

    messages = history + [{"role": "user", "content": message}]

    try:
        reply = call_chat_model(model_id, messages)
        request.state.provider_called = 
True   # da goi model -> khong thu lai chat
        result = {"reply": reply}
        if user:
            try:
                result["conversation_id"] = save_turn(db, user, conversation_id, "chat", message, reply)
                result["credits"] = credit_status(db, user)
            except (OperationalError, DBAPIError):
                # DB loi luc luu lich su -> VAN tra loi cho nguoi dung, chi khong luu
                db.rollback()
        return result
    except ValueError as e:
        refund_chat_credit(db, credit_log)
        return JSONResponse({"error": str(e)}, status_code=400)
    except requests.exceptions.HTTPError as e:
        refund_chat_credit(db, credit_log)
        detail = extract_openai_style_error(e)
        return JSONResponse({"error": f"Lỗi khi gọi dịch vụ chat: {detail or str(e)}"}, status_code=502)
    except requests.exceptions.RequestException as e:
        refund_chat_credit(db, credit_log)
        return JSONResponse({"error": f"Lỗi khi gọi dịch vụ chat: {str(e)}"}, status_code=502)


# =====================================================================
# TTS — Text to Speech qua Fish Audio (OpenRouter)
# =====================================================================
@app.post("/api/tts")
async def tts(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ (cần JSON)."}, status_code=400)

    text = body.get("text", "").strip()
    if not text:
        return JSONResponse({"error": "Thiếu 'text'."}, status_code=400)

    if not OPENROUTER_TTS_KEY:
        return JSONResponse({"error": "Server chưa cấu hình OPENROUTER_TTS_KEY."}, status_code=400)

    # Giới hạn độ dài để tránh 
request quá nặng
    text = text[:4000]

    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {OPENROUTER_TTS_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "fish-audio/s2.1-pro-free:free",
                "input": text,
                "voice": "alloy",
            },
            timeout=60,
        )
        resp.raise_for_status()
        return FastAPIResponse(
            content=resp.content,
            media_type=resp.headers.get("Content-Type", "audio/mpeg"),
        )
    except requests.exceptions.HTTPError as e:
        detail = ""
        try:
            detail = e.response.json().get("error", {}).get("message", "")
        except Exception:
            pass
        return JSONResponse({"error": f"Lỗi TTS: {detail or str(e)}"}, status_code=502)
    except requests.exceptions.RequestException as e:
        return JSONResponse({"error": f"Lỗi TTS: {str(e)}"}, status_code=502)


# =====================================================================
# Health check - dùng để kiểm tra database còn bền hay không
# =====================================================================
@app.get("/api/health")
async def health():
    """Báo trạng thái server + loại database đang dùng + độ trễ DB đo thật.

    - "postgresql" = database bền, dữ liệu giữ qua mọi lần deploy  -> OK
    - "sqlite"     = database tạm trên Render, MẤT SẠCH mỗi lần deploy -> cần sửa

    Luôn trả HTTP 200 (kể cả khi DB lỗi) để cron keep-alive vẫn ping được
    và để nhìn thấy nguyên nhân trong body thay vì chỉ thấy "500".
    """
    snap = db_snapshot()
    dialect = snap.get("dialect") or "unknown"
    persistent = dialect == "postgresql"
    db_ok = snap.get("error") is None
    warning = None
    if not db_ok:
        warning = (
            "Không kết nối được database: " + str(snap["error"])[:300]
            + " | pool_pre_ping sẽ tự mở lại connection ở request kế tiếp."
        )
    elif not persistent:
        warning = (
            "Database đang dùng SQLite tạm trên Render - mọi lần deploy sẽ XOÁ SẠCH "
            "tài khoản và lịch sử chat. Hãy đặt biến môi trường DATABASE_URL trỏ tới "
            "Postgres (Neon/Supabase) rồi deploy lại."
        )
    return {
        "status": "ok" if db_ok else "degraded",
        "db": dialect,
        "persistent": persistent,
        "users": snap.get("users", 0),
        "messages": 
snap.get("messages", 0),
        "db_ms": snap.get("ms", 0),
        "pool": snap.get("pool", {}),
        "uptime_seconds": int(time.time() - _STARTED_AT),
        "keep_alive_seconds": KEEP_ALIVE_SECONDS,
        "admin_emails_configured": bool(ADMIN_EMAILS),
        "warning": warning,
    }


@app.get("/api/warmup")
async def warmup():
    """Mở sẵn connection DB + làm mới cache cờ bật/tắt model.

    Dùng cho cron-job.org ping mỗi 10 phút để Render không ngủ và Neon
    không phải bắt TLS lại từ đầu -> người dùng không thấy lag.
    """
    result = warm_db()
    return {"status": "ok" if result["ok"] else "degraded", "warmup": result}


# =====================================================================
# Health check
# ===========================================================
==========
@app.get("/")
async def root():
    return {"status": "ok", "service": "INTELIGENT Backend is ok now"}


# =====================================================================
# QUÊN MẬT KHẨU — xác minh bằng tên + câu hỏi liên quan tới lịch sử chat
# =====================================================================
import unicodedata

_FORGOT_TRIES = {}   # email -> (so lan sai, thoi diem het han)


def _norm(s):
    """Chuan hoa chuoi de so sanh: bo dau, bo ky tu thua, viet thuong."""
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return " ".join(s.split())


def _word_overlap(answer, expected, min_ratio=0.6):
    """Kiem tra tra loi co chua it nhat min_ratio tu khoa cua hieu chuong."""
    a = set(_norm(answer).split())
    e = [w for w in _norm(expected).split() if len(w) > 2]
    if not e:
        return False
    hit = sum(1 for w in e if w in a)
    return hit >= max(1, int(len(e) * min_ratio))


def _forgot_questions(db, user):
    """Sinh 3-4 cau hoi xac minh tu 
thong tin + lich su chat cua user."""
    questions = []

    if user.full_name:
        questions.append({
            "id": "name",
            "q": "What is the full name you registered with?",
            "q_vi": "Họ tên bạn đã đăng ký là gì?",
        })

    # Tieu de cuoc tro chuyen moi nhat
    conv = (
        db.query(Conversation)
        .filter(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .first()
    )
    if conv and conv.title:
        questions.append({
            "id": "last_title",
            "q": "What is the title of your most recent conversation?",
            "q_vi": "Tiêu đề cuộc trò chuyện gần nhất của bạn là gì?",
        })

    # Tin nhan dau tien ban da gui
    first_msg = (
        db.query(Message)
        .join(Conversation, Message.conversation_id == 
Conversation.id)
        .filter(Conversation.user_id == user.id, Message.role == "user")
        .order_by(Message.id.asc())
        .first()
    )
    if first_msg and first_msg.content:
        questions.append({
            "id": "first_msg",
            "q": "What was the first thing you asked INTELIGENT?",
            "q_vi": "Câu đầu tiên bạn hỏi INTELIGENT là gì?",
        })

    if user.age:
        questions.append({
            "id": "age",
            "q": "How old are you?",
            "q_vi": "Bạn bao nhiêu tuổi?",
        })

    if user.country:
        questions.append({
            "id": "country",
            "q": "Which country did you select when signing up?",
            "q_vi": "Bạn đã chọn quốc gia nào khi đăng ký?",
        })

    if len(questions) < 2:
        questions.append({
            "id": "email",
            "q": "What is the email address you signed up with?",
            "q_vi": "Email bạn đã đăng ký là gì?",
        })

    return questions[:4]


@app.post("/api/auth/forgot/start")
async def forgot_start(request: Request, db: Session = Depends(get_db)):
    """Bắt đầu quên mật khẩu: trả về các câu hỏi xác minh (không trả đáp án)."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ."}, status_code=400)

    email = str(body.get("email", "") or "").strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user:
        return JSONResponse({"error": "Không tìm thấy tài khoản với email này."}, status_code=404)

    tries, until = _FORGOT_TRIES.get(email, (0, 0))
    import time as _time
    if tries >= 6 and _time.time() < until:
        return JSONResponse({"error": "Bạn đã thử quá nhiều lần. Vui lòng thử lại sau 15 phút."}, status_code=429)

    questions = _forgot_questions(db, user)
    return {
        "ok": True,
        "email": user.email,
        "questions": questions,
        "has_password": bool(user.password_hash),
    }


@app.post("/api/auth/forgot/reset")
async def forgot_reset(request: Request, db: Session = Depends(get_db)):
    """Kiểm tra đáp án + đặt mật khẩu mới."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ."}, status_code=400)

    email = str(body.get("email", "") or "").strip().lower()
    new_password = str(body.get("new_password", "") or "")
    answers = body.get("answers") or {}

    if len(new_password) < 6:
        return JSONResponse({"error": "Mật khẩu mới phải có ít nhất 6 ký tự."}, status_code=400)

    user = db.query(User).filter(User.email == email).first()
    if not user:
        return JSONResponse({"error": "Không tìm thấy tài khoản với email này."}, status_code=404)

    import time as _time
    tries, until = 
_FORGOT_TRIES.get(email, (0, 0))
    if tries >= 6 and _time.time() < until:
        return JSONResponse({"error": "Bạn đã thử quá nhiều lần. Vui lòng thử lại sau 15 phút."}, status_code=429)

    questions = _forgot_questions(db, user)
    expected = {}
    for q in questions:
        if q["id"] == "name":
            expected["name"] = user.full_name
        elif q["id"] == "last_title":
            conv = (
                db.query(Conversation)
                .filter(Conversation.user_id == user.id)
                .order_by(Conversation.updated_at.desc())
                .first()
            )
            expected["last_title"] = conv.title if conv else ""
        elif q["id"] == "first_msg":
            m = (
                db.query(Message)
                .join(Conversation, Message.conversation_id == Conversation.id)
                .filter(Conversation.user_id == user.id, Message.role == "user")
                .order_by(Message.id.asc())
                .first()
            )
            expected["first_msg"] = (m.content or "")[:120] if m else ""
        elif q["id"] == "age":
            expected["age"] = str(user.age or "")
        elif q["id"] == "country":
            expected["country"] = user.country or ""
        elif q["id"] == "email":
            expected["email"] = user.email or ""

    ok = True
    for qid, exp in expected.items():
        if not exp:
            continue
        ans = str(answers.get(qid, "") or "").strip()
        if qid == "age":
            good = _norm(ans) == _norm(exp)
        elif qid in ("name", "email"):
            good = _norm(ans) == _norm(exp) or _norm(exp) in _norm(ans)
        else:
            good = _word_overlap(ans, exp, 0.6)
        if not good:
            ok = False
            break

    if not ok:
        tries = tries + 1
        _FORGOT_TRIES[email] = (tries, _time.time() + 900)
        return JSONResponse(
            {"error": "Câu trả lời chưa đúng. Kiểm tra lại và thử lại."},
            status_code=400,
        )

    user.password_hash = hash_password(new_password)
    db.commit()
    _FORGOT_TRIES.pop(email, None)

    token = create_access_token(user.id)
    return {
        "ok": True,
        "token": token,
        "email": user.email,
        "name": getattr(user, "full_name", "") or "",
        "language": getattr(user, "language", None) or "vi",
    }
