"""Fishing Lucky - tro choi cau ca nhan credit.

TOAN BO viec random + tinh thuong nam o SERVER. Giao dien chi hien thi ket qua,
nen nguoi dung khong the sua code de gian lan.

Luat:
  * Moi tai khoan cau toi da 1 lan / ngay (UTC theo gio server). Luot cau FREE (ca xanh) la luot them.
  * Moi cau: Giun (2 credit) hoac Ca con nho (10 credit).
  * Ti le ra mau ca theo moi:
        Giun   : tim 90 / do 5 / xanh 4 / vang 1
        Ca con : tim 30 / do 40 / xanh 20 / vang 10
  * Thuong theo mau:
        tim  : 20 / 50 / 100 credit (moi muc 1/3)
        do   : 500 / 1000 credit (50/50)
        xanh : 1500 credit hoac 1 luot cau free (50/50)
        vang : 1.000.000.000 credit
"""
import secrets
from datetime import date

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from auth import get_current_user
from credits import FISH_SPEND_FEATURE, credit_status
from database import UsageLog, User, get_db

router = APIRouter(prefix="/api/fishing", tags=["fishing"])

_rng = secrets.SystemRandom()

BAITS = {
    "worm":   {"label": "Giun",         "cost": 2,  "weights": {"purple": 90, "red": 5,  "blue": 4,  "gold": 1}},
    "minnow": {"label": "Cá con nhỏ",   "cost": 10, "weights": {"purple": 30, "red": 40, "blue": 20, "gold": 10}},
}

GOLD_PRIZE = 1_000_000_000


def _pick_color(weights: dict) -> str:
    total = sum(weights.values())
    roll = _rng.uniform(0, total)
    acc = 0.0
    for color, w in weights.items():
        acc += w
        if roll < acc:
            return color
    return "purple"


def _prize(color: str) -> dict:
    if color == "purple":
        return {"type": "credit", "amount": _rng.choice([20, 50, 100])}
    if color == "red":
        return {"type": "credit", "amount": _rng.choice([500, 1000])}
    if color == "blue":
        if _rng.random() < 0.5:
            return {"type": "credit", "amount": 1500}
        return {"type": "free_cast", "amount": 1}
    return {"type": "credit", "amount": GOLD_PRIZE}  # gold


def _today() -> str:
    return date.today().isoformat()


def _spend_log(db: Session, user: User):
    return (
        db.query(UsageLog)
        .filter(UsageLog.user_id == user.id, UsageLog.feature == FISH_SPEND_FEATURE,
                UsageLog.usage_date == _today())
        .first()
    )


def _state(db: Session, user: User) -> dict:
    st = credit_status(db, user)
    free_casts = int(getattr(user, "fish_free_casts", 0) or 0)
    fished_today = (getattr(user, "last_fish_date", "") or "") == _today()
    return {
        "can_fish": (not fished_today) or free_casts > 0,
        "fished_today": fished_today,
        "free_casts": free_casts,
        "baits": [{"id": k, "label": v["label"], "cost": v["cost"], "weights": v["weights"]} for k, v in BAITS.items()],
        "credits": st,
    }


@router.get("/status")
async def fishing_status(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _state(db, user)


@router.post("/cast")
async def fishing_cast(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body request không hợp lệ."}, status_code=400)

    bait_id = str(body.get("bait", "") or "")
    bait = BAITS.get(bait_id)
    if not bait:
        return JSONResponse({"error": "Mồi câu không hợp lệ."}, status_code=400)

    if getattr(user, "is_blocked", False):
        return JSONResponse({"error": "Tài khoản của bạn đang bị khoá."}, status_code=403)

    # Khoa dong user -> 2 request song song khong the cau 2 lan (Postgres; SQLite bo qua)
    locked = db.query(User).filter(User.id == user.id).with_for_update().first() or user

    free_casts = int(locked.fish_free_casts or 0)
    fished_today = (locked.last_fish_date or "") == _today()
    use_free = False
    if fished_today:
        if free_casts <= 0:
            db.rollback()
            return JSONResponse({"error": "Hôm nay bạn đã câu rồi. Quay lại vào ngày mai nhé! 🎣"}, status_code=429)
        use_free = True

    cost = 0 if use_free else bait["cost"]
    if cost:
        st = credit_status(db, locked)
        if st["remaining"] < cost:
            db.rollback()
            return JSONResponse({"error": f"Không đủ credit cho mồi này (cần {cost} credit)."}, status_code=400)
        log = _spend_log(db, locked)
        if log:
            log.count += cost
        else:
            db.add(UsageLog(user_id=locked.id, feature=FISH_SPEND_FEATURE, usage_date=_today(), count=cost))

    if use_free:
        locked.fish_free_casts = free_casts - 1
    else:
        locked.last_fish_date = _today()

    color = _pick_color(bait["weights"])
    prize = _prize(color)
    if prize["type"] == "credit":
        locked.fish_bonus = float(locked.fish_bonus or 0) + prize["amount"]
    else:
        locked.fish_free_casts = int(locked.fish_free_casts or 0) + prize["amount"]

    db.commit()
    db.refresh(locked)

    out = _state(db, locked)
    out.update({"color": color, "prize": prize, "bait": bait_id, "cost": cost, "used_free_cast": use_free})
    return out
