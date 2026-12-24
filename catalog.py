"""Danh muc model chat + co bat/tat do admin quan ly.

Tach rieng khoi main.py de admin_api.py dung chung (khong import vong).
Provider:
- apinex.bond  : model mien phi co tien to "free/".
- UnoRouter    : model mien phi co hau to ":free".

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

UNOROUTER_API_KEYS = _parse_keys("UNOROUTER_API_KEY")
UNOROUTER_BASE_URL = os.environ.get("UNOROUTER_BASE_URL", "https://api.unorouter.ai/v1")


def _m(model: str, label: str):
    return {
        "label": label,
        "url": f"{APINEX_BASE_URL}/chat/completions",
        "keys": APINEX_API_KEYS,
        "model": model,
    }


def _uno(model: str, label: str):
    return {
        "label": label,
        "url": f"{UNOROUTER_BASE_URL}/chat/completions",
        "keys": UNOROUTER_API_KEYS,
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

    # ---- Qwen ----
    "qwen-3.8-max":         _m("free/qwen-3.8-max", "Qwen 3.8 MAX"),
    "qwen4-35B-A3B":        _m("free/qwen4-35B-A3B", "Qwen4-35B-A3B"),

    
    # ---- minimax ----
    "minimax-m3":          _m("free/minimax-m3", "minimax-M3"),
    "Minimax-m3.1-flash":  _m("free/minimax-m3.1-flash", "minimax-M3.1 Flash"),

    # ---- Gemini ----
    "Gemini-3-8-flash":    _m("free/gemini-3.8-flash", "Gemini 3.8 Flash"),
    "gemini-3.1-pro":      _m("free/gemini-3.1-pro", "Gemini 3.1 Pro"),
    "Gemini 4 hydrogen":   _m("free/gemini-4-hydrogen", "Gemini 4 Hydrogen"),

    # ---- Claude ----
    "claude-sonnet-4.6":   _m("free/claude-sonnet-4.6", "Claude 4.6 Sonnet"),
    "claude-opus-4.6":     _m("free/claude-opus-4.6", "Claude 4.6 Opus"),
    "claude-haiku-5-5":    _uno("claude-haiku-5-5:free", "Claude Haiku 5.5"),

    # ---- Kimi ----
    "Kimi-k3":             _m("free/kimi-k3", "Kimi K3"),
    "kimi-k2.8":           _m("free/kimi-k2.8", "Kimi K2.8"),

    # ---- GLM ----
    "glm-5.3":             _m("free/glm-5.3", "GLM 5.3"),
    "glm-5.3-flash":       _m("free/glm-5.3-flash", "GLM 5.3 Flash"),
    "glm-5.3-flashx":      _m("free/glm-5.3-flashx", "GLM 5.3 FlashX"),

    # ---- Mimo ----
    "Mimo v2.6":           _m("free/mimo-v2.6-flash", "Mimo V2.6 Flash"),
    "mimo-v2.6-pro":       _m("free/mimo-v2.6-pro", "Mimo V2.6 Pro"),

    # ---- Khac ----
    "Hy4":                 _m("free/hy4", "HY 4"),
    "hy4-flash":           _m("free/hy4-flash", "HY4 Flash"),
    "gpt-6-luna":          _m("free/gpt-6-luna", "GPT 6 Luna"),
    "Muse-spark-1.3":      _m("free/muse-spark-1.3", "Muse Spark 1.3"),
    "drex-v2.0":           _m("free/drex-v2.0", "Drex 2.0"),
}

DEFAULT_MODEL_ID = "Deepseek-v4-1-flash"

# =====================================================================
# MODEL THEO GÓI
#   free            : ChatGPT (GPT) + DeepSeek + GLM
#   inteligent_cold : gói Free + 2 model thêm
#   super_cold      : TẤT CẢ model
# Muốn đổi 2 model của gói Cold thì sửa COLD_EXTRA_MODELS.
# =====================================================================
FREE_MODELS = [
    "gpt-6-luna",
    "Deepseek-v4-1-flash", "deepseek-v4-flash", "Deepseek-v4-pro",
    "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx",
]
COLD_EXTRA_MODELS = ["claude-sonnet-4.6", "gemini-3.1-pro"]

PLAN_MODELS = {
    "free": set(FREE_MODELS),
    "inteligent_cold": set(FREE_MODELS) | set(COLD_EXTRA_MODELS),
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
