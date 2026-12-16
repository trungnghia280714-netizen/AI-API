import os
import time
from datetime import datetime

from sqlalchemy import create_engine, text, func, Column, Integer, String, Text, DateTime, ForeignKey, Boolean, Float
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./app.db")

# Render cấp URL Postgres dạng "postgres://" nhưng SQLAlchemy cần "postgresql://"
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)


def _normalize_db_url(url: str) -> str:
    """Chuẩn hoá DATABASE_URL để Neon không rớt connection.

    Neon ĐÓNG connection SSL đang rảnh (idle) -> request kế tiếp nhận lỗi
    "SSL connection has been closed unexpectedly" => app có cảm giác lag/chết.
    - Host Neon: tự thêm `sslmode=require` (bắt buộc TLS).
    - Không thêm connect_timeout ở URL vì đã truyền qua connect_args
      (psycopg2 sẽ báo lỗi "multiple values for keyword argument").
    """
    if not url.startswith("postgres"):
        return url
    base, sep, query = url.partition("?")
    params = [p for p in query.split("&") if p]
    keys = {p.split("=", 1)[0].lower() for p in params}
    if "neon.tech" in base and "sslmode" not in keys:
        params.append("sslmode=require")
    return base + ("?" + "&".join(params) if params else "")


if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    # Neon/Postgres: giữ connection sẵn để không phải bật TLS mỗi request
    # pool_pre_ping: Neon cắt connection idle -> tự kiểm tra và mở lại
    # pool_recycle: recycle trước khi Neon ngắt connection (Neon đóng idle ~5 phút)
    # pool_use_lifo: giữ vài connection "nóng" nhất, connection cũ bị bỏ trước
    engine = create_engine(
        _normalize_db_url(DATABASE_URL),
        pool_pre_ping=True,
        pool_recycle=280,
        pool_size=5,
        max_overflow=10,
        pool_timeout=20,
        pool_use_lifo=True,
        connect_args={"connect_timeout": 10},
    )
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=True)  # NULL nếu tài khoản đăng nhập bằng Google
    created_at = Column(DateTime, default=datetime.utcnow)
    settings_json = Column(Text, default="{}")  # lưu cài đặt (theme, v.v.) dạng JSON string
    plan = Column(String, default="free")  # "free" / "inteligent_cold" / "inteligent_super_cold"

    # ===== Quản trị (admin) =====
    is_admin = Column(Boolean, default=False)     # tài khoản có quyền vào trang /admin
    is_blocked = Column(Boolean, default=False)   # bị admin khoá -> không chat được
    extra_credits = Column(Float, default=0)      # admin cộng thêm credit cho user
    custom_limit = Column(Integer, nullable=True)  # admin đặt hạn mức riêng (số lượt), None = theo gói
    note = Column(Text, default="")               # ghi chú nội bộ về user

    # ===== Fishing Lucky =====
    fish_bonus = Column(Float, default=0)          # credit thắng được từ câu cá (cộng vào hạn mức mỗi ngày)
    fish_free_casts = Column(Integer, default=0)   # số lượt câu miễn phí (nhận từ cá xanh dương)
    last_fish_date = Column(String, default="")    # "YYYY-MM-DD" ngày câu gần nhất (giờ server)

    # ===== Hồ sơ người dùng (đăng ký) =====
    full_name = Column(Text, default="")         # họ và tên
    age = Column(Integer, nullable=True)         # tuổi
    country = Column(String, default="")         # quốc gia đã chọn
    language = Column(String, default="vi")      # ngôn ngữ giao diện + ngôn ngữ AI trả lời

    conversations = relationship(
        "Conversation", back_populates="user", cascade="all, delete-orphan"
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    tab = Column(String, default="chat")  # "chat" hoặc "code"
    title = Column(String, default="Cuộc trò chuyện mới")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user = relationship("User", back_populates="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.id",
    )


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False)
    role = Column(String, nullable=False)  # "user" hoặc "assistant"
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    conversation = relationship("Conversation", back_populates="messages")


class UsageLog(Base):
    """Đếm số lần dùng mỗi tính năng trong 1 ngày, theo từng user -> áp dụng hạn mức gói free."""
    __tablename__ = "usage_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    feature = Column(String, nullable=False)  # "chat" / "code" / "image" / "video"
    usage_date = Column(String, nullable=False)  # "YYYY-MM-DD" (giờ UTC)
    count = Column(Integer, default=0)


class ModelFlag(Base):
    """Admin bat/tat model: chi model co enabled=True moi hien cho nguoi dung."""
    __tablename__ = "model_flags"

    model_id = Column(String, primary_key=True)
    enabled = Column(Boolean, default=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)
    # create_all() chỉ tạo BẢNG MỚI, không tự thêm CỘT MỚI vào bảng đã tồn tại.
    # Tự vá các cột có thể bị thiếu do nâng cấp code sau khi bảng đã được tạo từ trước.
    new_columns = [
        "plan VARCHAR DEFAULT 'free'",
        "is_admin BOOLEAN DEFAULT FALSE",
        "is_blocked BOOLEAN DEFAULT FALSE",
        "extra_credits FLOAT DEFAULT 0",
        "custom_limit INTEGER",
        "note TEXT DEFAULT ''",
        "full_name TEXT DEFAULT ''",
        "age INTEGER",
        "country VARCHAR DEFAULT ''",
        "language VARCHAR DEFAULT 'vi'",
        "fish_bonus FLOAT DEFAULT 0",
        "fish_free_casts INTEGER DEFAULT 0",
        "last_fish_date VARCHAR DEFAULT ''",
    ]
    # Postgres: ADD COLUMN IF NOT EXISTS. SQLite: bo qua loi "IF NOT EXISTS" roi dung
    # ADD COLUMN thuong (loi "cot da ton tai" thi bo qua).
    for col in new_columns:
        for stmt in (
            f"ALTER TABLE users ADD COLUMN IF NOT EXISTS {col}",
            f"ALTER TABLE users ADD COLUMN {col}",
        ):
            try:
                with engine.begin() as conn:
                    conn.execute(text(stmt))
                break
            except Exception:
                continue


    # Index cho Postgres/Neon: FK khong tu tao index -> quet toan bo bang la cham
    index_statements = [
        "CREATE INDEX IF NOT EXISTS idx_usage_logs_user_feature_date ON usage_logs (user_id, feature, usage_date)",
        "CREATE INDEX IF NOT EXISTS idx_usage_logs_feature_date ON usage_logs (feature, usage_date)",
        "CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations (user_id)",
        "CREATE INDEX IF NOT EXISTS idx_conversations_user_updated ON conversations (user_id, updated_at)",
        "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages (conversation_id)",
        "CREATE INDEX IF NOT EXISTS idx_messages_created ON messages (created_at)",
    ]
    for stmt in index_statements:
        try:
            with engine.begin() as conn:
                conn.execute(text(stmt))
        except Exception:
            pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def db_snapshot():
    """Đo trạng thái DB thật: dialect, số user, số tin nhắn, thời gian query (ms).

    Dùng cho /api/health để nhìn thấy ngay độ trễ Neon và lỗi connection.
    """
    started = time.perf_counter()
    snap = {"dialect": None, "users": 0, "messages": 0, "ms": 0.0, "error": None, "pool": {}}
    db = SessionLocal()
    try:
        snap["dialect"] = db.get_bind().dialect.name
        snap["users"] = db.query(func.count(User.id)).scalar() or 0
        snap["messages"] = db.query(func.count(Message.id)).scalar() or 0
    except Exception as e:
        snap["error"] = str(e)
        try:
            db.rollback()
        except Exception:
            pass
    finally:
        db.close()
    snap["ms"] = round((time.perf_counter() - started) * 1000, 1)
    try:
        pool = engine.pool
        snap["pool"] = {
            "size": pool.size(),
            "checked_in": pool.checkedin(),
            "overflow": pool.overflow(),
            "recycle": getattr(pool, "_recycle", None),
        }
    except Exception:
        pass
    return snap


def warm_db():
    """Mở sẵn connection tới DB (dùng cho cron keep-alive Render).

    Giữ pool "nóng" để người dùng đầu tiên sau thời gian idle không bị chờ
    thêm ~1-2s cho bắt TLS + xác thực Neon.
    """
    started = time.perf_counter()
    ok, err = True, None
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as e:
        ok, err = False, str(e)
    return {"ok": ok, "error": err, "ms": round((time.perf_counter() - started) * 1000, 1)}
