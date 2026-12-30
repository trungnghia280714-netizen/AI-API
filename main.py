import hmac
import json
import os
import re
import secrets
import threading
import time
from datetime import date

import requests
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response as FastAPIResponse
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth import (
    ADMIN_EMAILS,
    create_access_token,
    get_admin_user,
    get_current_user,
    get_optional_user,
    hash_password,
    verify_password,
)
from admin_api import router as admin_router
from mailer import mail_configured, send_mail
from credits import (
    CREDIT_FEATURE,
    PLAN_CREDITS,
    consume_chat_credit,
    reset_free_once,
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
    min_plan_for_model,
    model_allowed_for_plan,
)
from database import (
    Conversation,
    Message,
    ModelFlag,
    SessionLocal,
    UsageLog,
    User,
    db_snapshot,
    get_db,
    init_db,
    warm_db,
)

# =====================================================================
# Cấu hình từ biến môi trường (KHÔNG hardcode key)
# =====================================================================

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
OPENROUTER_TTS_KEY = os.environ.get("OPENROUTER_TTS_KEY", "")

# Tên ngôn ngữ cho system prompt (khớp các mã ngôn ngữ trên giao diện)
LANG_NAMES = {
    "en": "English", "vi": "Vietnamese", "es": "Spanish", "fr": "French",
    "de": "German", "pt": "Portuguese", "it": "Italian", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean", "id": "Indonesian", "th": "Thai",
    "hi": "Hindi", "ar": "Arabic",
}

app = FastAPI(title="INTELIGENT Backend")

# =====================================================================
# BẢO TRÌ: admin bật thì mọi người dùng thường bị chặn
# (khai báo TRƯỚC CORSMiddleware để phản hồi 503 vẫn có header CORS)
# =====================================================================
MAINTENANCE_KEY = "__maintenance"
MAINTENANCE_MSG = "Máy chủ đang lỗi, sẽ có lại sau thời gian ngắn."
OPEN_PATHS = ("/api/status", "/api/health", "/api/admin/", "/api/auth/login", "/api/auth/google")


def maintenance_on(db: Session) -> bool:
    row = db.query(ModelFlag).filter(ModelFlag.model_id == MAINTENANCE_KEY).first()
    return bool(row and row.enabled)


def is_admin_request(request: Request, db: Session) -> bool:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        return False
    try:
        get_admin_user(HTTPAuthorizationCredentials(scheme=scheme, credentials=token), db)
        return True
    except HTTPException:
        return False


@app.middleware("http")
async def maintenance_gate(request: Request, call_next):
    path = request.url.path
    if request.method != "OPTIONS" and path.startswith("/api/") and not path.startswith(OPEN_PATHS):
        db = SessionLocal()
        try:
            blocked = maintenance_on(db) and not is_admin_request(request, db)
        finally:
            db.close()
        if blocked:
            return JSONResponse({"error": MAINTENANCE_MSG}, status_code=503)
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(admin_router)


@app.get("/api/status")
async def site_status(request: Request, db: Session = Depends(get_db)):
    return {"maintenance": maintenance_on(db) and not is_admin_request(request, db)}


@app.get("/api/admin/maintenance")
async def get_maintenance(admin: User = Depends(get_admin_user), db: Session = Depends(get_db)):
    return {"on": maintenance_on(db)}


@app.post("/api/admin/maintenance")
async def set_maintenance(request: Request, admin: User = Depends(get_admin_user), db: Session = Depends(get_db)):
    body = await request.json()
    row = db.query(ModelFlag).filter(ModelFlag.model_id == MAINTENANCE_KEY).first()
    if not row:
        row = ModelFlag(model_id=MAINTENANCE_KEY)
        db.add(row)
    row.enabled = body.get("on") is True
    db.commit()
    return {"on": row.enabled}


@app.on_event("startup")
def on_startup():
    init_db()
    db = SessionLocal()
    try:
        reset_free_once(db, "__reset_free_2026_12_26")
    finally:
        db.close()


# =====================================================================
# Gọi model chat theo model_id trong MODEL_CATALOG
# =====================================================================
def call_chat_model(model_id: str, messages: list, temperature: float = 0.7, max_tokens: int = 4096):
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
    for key in entry["keys"]:
        try:
            resp = requests.post(
                entry["url"],
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body,
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            message = data["choices"][0]["message"]
            content = message.get("content") or ""
            # DeepSeek reasoning trả phần suy luận riêng — lấy content câu trả lời cuối
            if not content:
                reasoning = message.get("reasoning") or message.get("reasoning_content")
                if reasoning:
                    content = "(Model đang suy luận nhưng chưa kịp trả lời — thử tăng max_tokens)"
            return content
        except requests.exceptions.HTTPError as e:
            last_error = e
            if e.response is not None and e.response.status_code in (401, 429):
                continue  # key này hết hạn mức hoặc sai -> thử key kế tiếp
            raise
    raise last_error


def extract_openai_style_error(e: requests.exceptions.HTTPError) -> str:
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

    db.add(Message(conversation_id=conv.id, role="user", content=user_text))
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
        age = int(age) if age not in (None, "", "null") else None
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
        return JSONResponse({"error": "Thiếu 'credential' (Google ID token)."}, status_code=400)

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
async def list_models(user=Depends(get_optional_user), db: Session = Depends(get_db)):
    """Chi tra ve model dang duoc admin BAT. Moi model kem co `allowed` (goi hien tai co dung duoc khong)
    va `required_plan` (goi toi thieu) de giao dien hien o khoa."""
    flags = get_model_flags(db)
    plan = get_user_plan(user) if user is not None else "free"
    return [
        {
            "id": model_id,
            "label": entry["label"],
            "available": bool(entry["keys"]),
            "allowed": model_allowed_for_plan(model_id, plan),
            "required_plan": min_plan_for_model(model_id),
        }
        for model_id, entry in MODEL_CATALOG.items()
        if flags.get(model_id, True)
    ]


# =====================================================================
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
        return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)
    db.delete(conv)
    db.commit()
    return {"ok": True}


# =====================================================================
# SETTINGS
# =====================================================================
@app.get("/api/settings")
async def get_settings(user: User = Depends(get_current_user)):
    return json.loads(user.settings_json or "{}")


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


# =====================================================================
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
    incognito = body.get("incognito") is True   # ẩn danh: không lưu hội thoại
    model_id = body.get("model_id", DEFAULT_MODEL_ID)

    if not message:
        return JSONResponse({"error": "Thiếu 'message'."}, status_code=400)

    language = str(body.get("language", "") or "").strip()[:8]
    if language and language != "auto":
        lang_name = LANG_NAMES.get(language, language)
        history = [{"role": "system", "content": f"Always answer in {lang_name}. If the user writes in another language, still reply in {lang_name}."}] + list(history or [])

    if model_id not in MODEL_CATALOG:
        return JSONResponse({"error": f"Model '{model_id}' không hợp lệ."}, status_code=400)

    if not get_model_flags(db).get(model_id, True):
        return JSONResponse(
            {"error": "Model này đang tạm thời không khả dụng. Vui lòng chọn model khác."},
            status_code=400,
        )

    if user is not None and getattr(user, "is_blocked", False):
        return JSONResponse(
            {"error": "Tài khoản của bạn đang bị khoá. Liên hệ quản trị viên nếu cần hỗ trợ."},
            status_code=403,
        )

    plan = get_user_plan(user) if user is not None else "free"
    if not model_allowed_for_plan(model_id, plan):
        return JSONResponse(
            {"error": "Model này cần gói cao hơn. Hãy nâng gói trong Cài đặt để dùng.",
             "required_plan": min_plan_for_model(model_id)},
            status_code=403,
        )

    usage_error, credit_log = consume_chat_credit(db, user)
    if usage_error:
        status = 403 if (user is not None and getattr(user, "is_blocked", False)) else 429
        return JSONResponse({"error": usage_error, "credits": credit_status(db, user)}, status_code=status)

    messages = history + [{"role": "user", "content": message}]

    try:
        reply = call_chat_model(model_id, messages)
        result = {"reply": reply}
        if user:
            if not incognito:
                result["conversation_id"] = save_turn(db, user, conversation_id, "chat", message, reply)
            result["credits"] = credit_status(db, user)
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

    # Giới hạn độ dài để tránh request quá nặng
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
        "messages": snap.get("messages", 0),
        "db_ms": snap.get("ms", 0),
        "pool": snap.get("pool", {}),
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
# =====================================================================
@app.get("/")
async def root():
    return {"status": "ok", "service": "INTELIGENT Backend is ok now"}


# =====================================================================
# QUÊN MẬT KHẨU — gửi mã 6 số qua Gmail
# Mã được giữ trong RAM (mất khi server khởi động lại, chỉ đúng khi chạy 1 worker)
# =====================================================================
CODE_TTL = 600          # mã sống 10 phút
CODE_MAX_TRIES = 5      # nhập sai tối đa 5 lần / mã
SEND_COOLDOWN = 60      # 60s mới được gửi lại
SENDS_PER_HOUR = 5      # mỗi email tối đa 5 mã / giờ
SENDS_PER_DAY = 200     # chặn spam làm cạn hạn mức Gmail

_codes = {}      # email -> {"code", "expires", "tries"}
_sends = {}      # email -> [thời điểm gửi]
_all_sends = []  # thời điểm gửi của toàn server
_lock = threading.Lock()


def _deliver_code(email: str, code: str):
    try:
        send_mail(
            email,
            "Mã xác minh INTELIGENT",
            f"Mã đặt lại mật khẩu của bạn là: {code}\n\n"
            f"Mã có hiệu lực trong {CODE_TTL // 60} phút.\n"
            "Nếu bạn không yêu cầu, hãy bỏ qua email này.",
        )
    except Exception as e:
        print(f"[mail] gui ma that bai: {e}")


@app.post("/api/auth/forgot/start")
async def forgot_start(request: Request, background: BackgroundTasks, db: Session = Depends(get_db)):
    """Gửi mã xác minh. Luôn trả cùng một kết quả để không lộ email nào đã đăng ký."""
    try:
        body = await request.json()
        email = str(body.get("email", "") or "").strip().lower()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ."}, status_code=400)

    if not EMAIL_RE.match(email):
        return JSONResponse({"error": "Email không hợp lệ."}, status_code=400)
    if not mail_configured():
        return JSONResponse({"error": "Server chưa cấu hình gửi email."}, status_code=503)

    exists = db.query(User.id).filter(User.email == email).first() is not None
    now = time.time()
    with _lock:
        _all_sends[:] = [t for t in _all_sends if now - t < 86400]
        recent = [t for t in _sends.get(email, []) if now - t < 3600]
        limited = (
            (recent and now - recent[-1] < SEND_COOLDOWN)
            or len(recent) >= SENDS_PER_HOUR
            or len(_all_sends) >= SENDS_PER_DAY
        )
        if exists and not limited:
            code = f"{secrets.randbelow(1_000_000):06d}"
            _codes[email] = {"code": code, "expires": now + CODE_TTL, "tries": 0}
            _sends[email] = recent + [now]
            _all_sends.append(now)
            background.add_task(_deliver_code, email, code)

    return {"ok": True, "message": "Nếu email đã đăng ký, mã xác minh sẽ được gửi trong ít phút."}


@app.post("/api/auth/forgot/reset")
async def forgot_reset(request: Request, db: Session = Depends(get_db)):
    """Kiểm tra mã + đặt mật khẩu mới."""
    try:
        body = await request.json()
        email = str(body.get("email", "") or "").strip().lower()
        code = str(body.get("code", "") or "").strip()
        new_password = str(body.get("new_password", "") or "")
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ."}, status_code=400)

    if len(new_password) < 6:
        return JSONResponse({"error": "Mật khẩu mới phải có ít nhất 6 ký tự."}, status_code=400)

    bad = JSONResponse({"error": "Mã không đúng hoặc đã hết hạn."}, status_code=400)
    with _lock:
        item = _codes.get(email)
        if not item or time.time() > item["expires"] or item["tries"] >= CODE_MAX_TRIES:
            return bad
        if not hmac.compare_digest(item["code"].encode(), code.encode()):
            item["tries"] += 1
            return bad
        _codes.pop(email)  # mã chỉ dùng được 1 lần

    user = db.query(User).filter(User.email == email).first()
    if not user:
        return bad
    user.password_hash = hash_password(new_password)
    db.commit()

    return {
        "ok": True,
        "token": create_access_token(user.id),
        "email": user.email,
        "name": getattr(user, "full_name", "") or "",
        "language": getattr(user, "language", None) or "vi",
    }
