
import datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import case, func, or_
from sqlalchemy.orm import Session

from auth import get_admin_user
from catalog import MODEL_CATALOG, get_model_flags, set_model_flag
from credits import (
    PLAN_CREDITS,
    credit_status,
    reset_today_usage,
    set_user_plan,
)
from database import Conversation, Message, UsageLog, User, get_db

router = APIRouter(prefix="/api/admin", tags=["admin"])

UTC_TODAY = "chat"


def _day_start():
    return datetime.datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)


def _bulk_counts(db: Session, users):
    """Dem conversation / message / luot-chat-hom-nay cho NHIEU user bang 3 query thay vi 3N.

    Neon: moi query la 1 lan round-trip mang (~30-50ms). Truoc day 50 user = 202 query
    (7-10 giay), gio con 5 query (<1 giay).
    """
    ids = [u.id for u in users]
    if not ids:
        return {}, {}, {}
    conv_counts = dict(
        db.query(Conversation.user_id, func.count(Conversation.id))
        .filter(Conversation.user_id.in_(ids))
        .group_by(Conversation.user_id)
        .all()
    )
    msg_counts = dict(
        db.query(Conversation.user_id, func.count(Message.id))
        .join(Message, Message.conversation_id == Conversation.id)
        .filter(Conversation.user_id.in_(ids))
        .group_by(Conversation.user_id)
        .all()
    )
    chat_counts = dict(
        db.query(UsageLog.user_id, func.coalesce(func.sum(UsageLog.count), 0))
        .filter(UsageLog.user_id.in_(ids), UsageLog.feature == UTC_TODAY,
                UsageLog.usage_date == datetime.date.today().isoformat())
        .group_by(UsageLog.user_id)
        .all()
    )
    return conv_counts, msg_counts, chat_counts


def _user_row(db: Session, u: User, bulk=None) -> dict:
    """bulk = (conv_count, msg_count, chats_today, used_chats) neu da tinh san."""
    if bulk:
        conv_count, msg_count, chats_today, used_chats = bulk
        st = credit_status(db, u, used_chats=used_chats)
    else:
        st = credit_status(db, u)
        conv_count = db.query(func.count(Conversation.id)).filter(Conversation.user_id == u.id).scalar() or 0
        msg_count = db.query(func.count(Message.id)).join(
            Conversation, Message.conversation_id == Conversation.id
        ).filter(Conversation.user_id == u.id).scalar() or 0
        chats_today = (
            db.query(func.coalesce(func.sum(UsageLog.count), 0))
            .filter(UsageLog.user_id == u.id, UsageLog.feature == UTC_TODAY,
                    UsageLog.usage_date == datetime.date.today().isoformat())
            .scalar()
            or 0
        )
    return {
        "id": u.id,
        "email": u.email,
        "created_at": u.created_at.isoformat() if u.created_at else None,
        "plan": st["plan"],
        "plan_label": st["plan_label"],
        "is_admin": bool(u.is_admin),
        "is_blocked": bool(u.is_blocked),
        "extra_credits": float(u.extra_credits or 0),
        "custom_limit": u.custom_limit,
        "note": u.note or "",
        "has_password": bool(u.password_hash),
        "conversations": conv_count,
        "messages": msg_count,
        "chats_today": int(chats_today),
        "credits": st,
    }


@router.get("/me")
async def admin_me(user: User = Depends(get_admin_user)):
    return {"email": user.email, "id": user.id, "is_admin": True}


@router.get("/stats")
async def stats(user: User = Depends(get_admin_user), db: Session = Depends(get_db)):
    now = datetime.datetime.utcnow()
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week = day - datetime.timedelta(days=7)

    # Gom 5 query dem user vao 1 query (Neon: moi query la 1 round-trip mang)
    urow = db.query(
        func.count(User.id),
        func.coalesce(func.sum(case((User.is_admin.is_(True), 1), else_=0)), 0),
        func.coalesce(func.sum(case((User.is_blocked.is_(True), 1), else_=0)), 0),
        func.coalesce(func.sum(case((User.created_at >= day, 1), else_=0)), 0),
        func.coalesce(func.sum(case((User.created_at >= week, 1), else_=0)), 0),
    ).one()
    total_users, admins, blocked, new_today, new_week = (int(x or 0) for x in urow)

    total_convs = db.query(func.count(Conversation.id)).scalar() or 0
    mrow = db.query(
        func.count(Message.id),
        func.coalesce(func.sum(case((Message.created_at >= day, 1), else_=0)), 0),
    ).one()
    total_msgs, msgs_today = (int(x or 0) for x in mrow)
    chats_today = (
        db.query(func.coalesce(func.sum(UsageLog.count), 0))
        .filter(UsageLog.feature == UTC_TODAY, UsageLog.usage_date == datetime.date.today().isoformat())
        .scalar()
        or 0
    )

    # top 5 dùng nhiều nhất hôm nay
    rows = (
        db.query(UsageLog.user_id, func.sum(UsageLog.count).label("c"))
        .filter(UsageLog.feature == UTC_TODAY, UsageLog.usage_date == datetime.date.today().isoformat())
        .group_by(UsageLog.user_id)
        .order_by(func.sum(UsageLog.count).desc())
        .limit(5)
        .all()
    )
    top = []
    if rows:
        uids = [uid for uid, _c in rows]
        emails = dict(db.query(User.id, User.email).filter(User.id.in_(uids)).all())
        for uid, c in rows:
            if uid in emails:
                top.append({"email": emails[uid], "chats_today": int(c or 0)})

    # tin nhắn mới nhất
    recent = (
        db.query(Message, User.email)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .join(User, Conversation.user_id == User.id)
        .order_by(Message.id.desc())
        .limit(10)
        .all()
    )
    recent_msgs = [
        {
            "id": m.id,
            "email": email,
            "role": m.role,
            "content": (m.content or "")[:300],
            "created_at": m.created_at.isoformat() if m.created_at else None,
        }
        for m, email in recent
    ]

    return {
        "total_users": total_users,
        "admins": admins,
        "blocked": blocked,
        "new_today": new_today,
        "new_week": new_week,
        "total_conversations": total_convs,
        "total_messages": total_msgs,
        "messages_today": msgs_today,
        "chats_today": int(chats_today),
        "top_users_today": top,
        "recent_messages": recent_msgs,
        "plans": [{"id": k, "label": v} for k, v in PLAN_CREDITS.items()],
    }


@router.get("/users")
async def list_users(
    request: Request,
    q: str = "",
    plan: str = "",
    status: str = "",
    limit: int = 50,
    offset: int = 0,
    user: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    query = db.query(User)
    if q:
        like = f"%{q.strip().lower()}%"
        query = query.filter(func.lower(User.email).like(like))
    if plan:
        query = query.filter(or_(User.plan == plan,
                                 func.coalesce(User.settings_json, "").like(f'%"{plan}"%')))
    if status == "blocked":
        query = query.filter(User.is_blocked.is_(True))
    elif status == "active":
        query = query.filter(User.is_blocked.is_(False))
    elif status == "admin":
        query = query.filter(User.is_admin.is_(True))

    total = query.count()
    users = query.order_by(User.id.desc()).limit(min(limit, 200)).offset(max(offset, 0)).all()
    conv_counts, msg_counts, chat_counts = _bulk_counts(db, users)
    rows = []
    for u in users:
        bulk = (
            conv_counts.get(u.id, 0),
            msg_counts.get(u.id, 0),
            chat_counts.get(u.id, 0),
            chat_counts.get(u.id, 0),
        )
        rows.append(_user_row(db, u, bulk))
    return {
        "total": total,
        "users": rows,
    }


@router.get("/users/{user_id}")
async def get_user_detail(
    user_id: int,
    user: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
    data = _user_row(db, u)

    convs = (
        db.query(Conversation)
        .filter(Conversation.user_id == u.id)
        .order_by(Conversation.updated_at.desc())
        .limit(100)
        .all()
    )
    data["conversation_list"] = [
        {
            "id": c.id,
            "title": c.title,
            "tab": c.tab,
            "updated_at": c.updated_at.isoformat() if c.updated_at else None,
            "messages": len(c.messages),
        }
        for c in convs
    ]

    # lượt dùng 7 ngày gần nhất
    logs = (
        db.query(UsageLog)
        .filter(UsageLog.user_id == u.id)
        .order_by(UsageLog.usage_date.desc())
        .limit(10)
        .all()
    )
    data["usage_logs"] = [
        {"date": l.usage_date, "feature": l.feature, "count": l.count} for l in logs
    ]
    return data


@router.patch("/users/{user_id}")
async def update_user(
    user_id: int,
    request: Request,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ (cần JSON)."}, status_code=400)

    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        return JSONResponse({"error": "Không tìm thấy tài khoản."}, status_code=404)

    if "plan" in body and body["plan"]:
        if body["plan"] not in PLAN_CREDITS:
            return JSONResponse({"error": "Gói không hợp lệ."}, status_code=400)
        set_user_plan(u, body["plan"])

    if "is_blocked" in body:
        u.is_blocked = bool(body["is_blocked"])

    if "is_admin" in body:
        if u.id == admin.id and not body["is_admin"]:
            return JSONResponse({"error": "Không thể tự bỏ quyền admin của chính mình."}, status_code=400)
        u.is_admin = bool(body["is_admin"])

    if "extra_credits" in body:
        try:
            u.extra_credits = max(float(body["extra_credits"] or 0), 0)
        except (TypeError, ValueError):
            return JSONResponse({"error": "extra_credits phải là số."}, status_code=400)

    if "custom_limit" in body:
        v = body["custom_limit"]
        if v in (None, "", 0, "0"):
            u.custom_limit = None
        else:
            try:
                u.custom_limit = max(int(v), 0)
            except (TypeError, ValueError):
                return JSONResponse({"error": "custom_limit phải là số nguyên."}, status_code=400)

    if "note" in body:
        u.note = str(body["note"] or "")[:2000]

    db.add(u)
    db.commit()
    db.refresh(u)
    return _user_row(db, u)


@router.post("/users/{user_id}/reset-usage")
async def reset_usage(
    user_id: int,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        return JSONResponse({"error": "Không tìm thấy tài khoản."}, status_code=404)
    n = reset_today_usage(db, u)
    return {"ok": True, "reset_chats": n, "user": _user_row(db, u)}


@router.delete("/users/{user_id}")
async def delete_user(
    user_id: int,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        return JSONResponse({"error": "Không tìm thấy tài khoản."}, status_code=404)
    if u.id == admin.id:
        return JSONResponse({"error": "Không thể xoá chính tài khoản đang đăng nhập."}, status_code=400)
    email = u.email
    db.delete(u)  # cascade xoá luôn conversations + messages
    db.commit()
    return {"ok": True, "deleted_email": email}


@router.get("/users/{user_id}/messages")
async def user_messages(
    user_id: int,
    limit: int = 100,
    offset: int = 0,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
    rows = (
        db.query(Message, Conversation.title, Conversation.id)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .filter(Conversation.user_id == u.id)
        .order_by(Message.id.desc())
        .limit(min(limit, 500))
        .offset(max(offset, 0))
        .all()
    )
    return {
        "email": u.email,
        "messages": [
            {
                "id": m.id,
                "conversation_id": cid,
                "conversation_title": title,
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m, title, cid in rows
        ],
    }


@router.get("/messages")
async def search_messages(
    q: str = "",
    limit: int = 100,
    offset: int = 0,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Tìm kiếm nội dung tin nhắn của mọi người dùng."""
    query = db.query(Message, User.email, Conversation.title, Conversation.id).join(
        Conversation, Message.conversation_id == Conversation.id
    ).join(User, Conversation.user_id == User.id)
    if q:
        query = query.filter(Message.content.ilike(f"%{q.strip()}%"))
    total = query.count()
    rows = query.order_by(Message.id.desc()).limit(min(limit, 300)).offset(max(offset, 0)).all()
    return {
        "total": total,
        "messages": [
            {
                "id": m.id,
                "email": email,
                "conversation_id": cid,
                "conversation_title": title,
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m, email, title, cid in rows
        ],
    }


@router.get("/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: int,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    c = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
    u = db.query(User).filter(User.id == c.user_id).first()
    return {
        "id": c.id,
        "title": c.title,
        "tab": c.tab,
        "email": u.email if u else None,
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in c.messages
        ],
    }


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: int,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    c = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if not c:
        return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)
    db.delete(c)
    db.commit()
    return {"ok": True}


# =====================================================================
# BAT / TAT MODEL
# =====================================================================
@router.get("/models")
async def admin_models(user: User = Depends(get_admin_user), db: Session = Depends(get_db)):
    """Danh sach TOAN BO model kem trang thai bat/tat (admin thay ca model dang tat)."""
    flags = get_model_flags(db)
    rows = []
    for mid, entry in MODEL_CATALOG.items():
        rows.append({
            "id": mid,
            "label": entry.get("label", mid),
            "model": entry.get("model", ""),
            "enabled": bool(flags.get(mid, True)),
            "available": bool(entry.get("keys")),
        })
    return {
        "models": rows,
        "total": len(rows),
        "enabled_count": sum(1 for r in rows if r["enabled"]),
    }


@router.patch("/models/{model_id}")
async def admin_update_model(
    model_id: str,
    request: Request,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Bat/tat 1 model. Body: {"enabled": true|false}"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request khong hop le (can JSON)."}, status_code=400)

    if model_id not in MODEL_CATALOG:
        return JSONResponse({"error": "Khong tim thay model nay."}, status_code=404)

    enabled = bool(body.get("enabled"))
    set_model_flag(db, model_id, enabled)
    return {"ok": True, "id": model_id, "enabled": enabled}


@router.patch("/models")
async def admin_update_models_bulk(
    request: Request,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Bat/tat nhieu model mot luot. Body: {"enabled": true|false, "ids": ["a","b"]} (thieu ids = tat ca)"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request khong hop le (can JSON)."}, status_code=400)

    enabled = bool(body.get("enabled"))
    ids = body.get("ids") or list(MODEL_CATALOG.keys())
    changed = []
    for mid in ids:
        if mid in MODEL_CATALOG:
            set_model_flag(db, mid, enabled)
            changed.append(mid)
    flags = get_model_flags(db)
    return {
        "ok": True,
        "changed": changed,
        "enabled_count": sum(1 for m in MODEL_CATALOG if flags.get(m, True)),
        "total": len(MODEL_CATALOG),
    }
