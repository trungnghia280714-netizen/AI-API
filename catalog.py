"""Danh muc model chat + co bat/tat do admin quan ly.

Tach rieng khoi main.py de admin_api.py dung chung (khong import vong).
Provider:
- apinex.bond  : model mien phi co tien to "free/".

Toi uu Neon: co bat/tat duoc cache trong RAM (15s) de /api/models va
/api/chat khong phai hoi DB moi lan goi.
"""
import os
import time

from sqlalchemy.orm import Session


def _parse_keys(env_name: str) -> list:
    """Moi bien co the chua NHIEU key cach nhau bang dau phay."""
    raw = os.environ.get(env_name, "")
    return [k.strip() for k in raw.split(",") if k.strip()]


APINEX_API_KEYS = _parse_keys("APINEX_API_KEY")
APINEX_BASE_URL = os.environ.get("APINEX_BASE_URL", "https://apinex.bond/v1")

def _m(model: str, label: str):
    return {
        "label": label,
        "url": f"{APINEX_BASE_URL}/chat/completions",
        "keys": APINEX_API_KEYS,
        "model": model,
    }


# =====================================================================
# DANH SACH MODEL
# =====================================================================
MODEL_CATALOG = {
    # ---- DeepSeek ----
    "Deepseek-v4-1-flash": _m("free/deepseek-v4.1-flash", "DeepSeek V4.1 Flash"),
    "deepseek-v4-flash":   _m("free/deepseek-v4-flash-0731", "DeepSeek V4 Flash"),
    "Deepseek-v4-1-flash-1214": _m("free/deepseek-v4.1-flash-1214", "DeepSeek V4.1 Flash 1214"),
    "Deepseek-v4-pro":     _m("free/deepseek-v4-pro-0813", "DeepSeek V4 Pro"),

    # ---- GPT ----
    "gpt-6-luna":          _m("free/gpt-6-luna", "GPT 6 Luna"),

    # ---- Kimi ----
    "Kimi-k3":             _m("free/kimi-k3", "Kimi K3"),
    "kimi-k2.8":           _m("free/kimi-k2.8", "Kimi K2.8"),
}

DEFAULT_MODEL_ID = "Deepseek-v4-1-flash"

# =====================================================================
# MODEL THEO GÓI: hiện mọi gói đều dùng được tất cả model ở trên
# (các gói chỉ khác nhau về credit)
# =====================================================================
PLAN_MODELS = {
    "free": None,
    "inteligent_cold": None,
    "inteligent_super_cold": None,   # None = tất cả model
}
_PLAN_ORDER = ["free", "inteligent_cold", "inteligent_super_cold"]


def model_allowed_for_plan(model_id: str, plan: str) -> bool:
    allowed = PLAN_MODELS.get(plan, PLAN_MODELS["free"])
    return allowed is None or model_id in allowed


def min_plan_for_model(model_id: str) -> str:
    for p in _PLAN_ORDER:
        if model_allowed_for_plan(model_id, p):
            return p
    return "inteligent_super_cold"

_flags_cache = {"ts": 0.0, "data": {}}
FLAGS_TTL = 15.0


def invalidate_flags_cache():
    _flags_cache["ts"] = 0.0
    _flags_cache["data"] = {}


def get_model_flags(db: Session) -> dict:
    """Co bat/tat cua tung model. Model chua co trong DB = mac dinh BAT.
    Cache 15s trong RAM de khong phai query DB moi request."""
    now = time.time()
    if now - _flags_cache["ts"] < FLAGS_TTL and _flags_cache["data"]:
        return _flags_cache["data"]
    data = {}
    try:
        from database import ModelFlag
        for r in db.query(ModelFlag).all():
            data[r.model_id] = bool(r.enabled)
    except Exception:
        return {}
    _flags_cache["ts"] = now
    _flags_cache["data"] = data
    return data


def is_model_enabled(db: Session, model_id: str) -> bool:
    return get_model_flags(db).get(model_id, True)


def set_model_flag(db: Session, model_id: str, enabled: bool) -> bool:
    """Bat/tat 1 model (tao dong neu chua co). Tra ve trang thai moi."""
    from database import ModelFlag
    flag = db.query(ModelFlag).filter(ModelFlag.model_id == model_id).first()
    if flag is None:
        flag = ModelFlag(model_id=model_id)
        db.add(flag)
    flag.enabled = bool(enabled)
    db.commit()
    invalidate_flags_cache()
    return bool(flag.enabled)
