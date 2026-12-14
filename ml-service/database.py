import os
import ssl
from datetime import datetime, timezone
from urllib.parse import quote_plus, urlparse, urlunparse, parse_qs, urlencode
from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DEFAULT_SQLITE_PATH = os.path.join(PROJECT_ROOT, "database", "deepfake.db").replace("\\", "/")

def _normalize_postgres_url(db_url):
    if not db_url.startswith(("postgres://", "postgresql://")):
        return db_url, {}
    parsed = urlparse(db_url)
    qs = parse_qs(parsed.query)
    ssl_mode = qs.pop("sslmode", [None])[0]
    qs.pop("channel_binding", None)
    clean_query = urlencode(qs, doseq=True)
    new_url = urlunparse(("postgresql+pg8000", parsed.netloc, parsed.path, parsed.params, clean_query, parsed.fragment))
    connect_args = {}
    if ssl_mode == "disable":
        connect_args["ssl_context"] = False
    elif ssl_mode in ("require", "verify-ca", "verify-full"):
        connect_args["ssl_context"] = ssl.create_default_context()
    return new_url, connect_args

def get_database_engine():
    db_url = os.getenv("DATABASE_URL")
    db_pass = os.getenv("DB_PASSWORD")
    db_user = os.getenv("DB_USER", "root")
    db_host = os.getenv("DB_HOST", "127.0.0.1")
    db_port = os.getenv("DB_PORT", "3306")
    db_name = os.getenv("DB_NAME", "deepfake_db")

    if db_url:
        try:
            norm_url, connect_args = _normalize_postgres_url(db_url)
            eng = create_engine(norm_url, connect_args=connect_args, pool_pre_ping=True)
            with eng.connect():
                pass
            print("[database] Connected to DATABASE_URL.")
            return eng
        except Exception:
            raise RuntimeError("Configured DATABASE_URL is unavailable; not falling back to local storage.") from None

    if db_pass:
        mysql_url = f"mysql+mysqlconnector://{db_user}:{quote_plus(db_pass)}@{db_host}:{db_port}/{db_name}"
        try:
            eng = create_engine(mysql_url)
            with eng.connect():
                pass
            print(f"[database] Connected to MySQL database at {db_host}:{db_port}/{db_name}")
            return eng
        except Exception:
            raise RuntimeError("Configured MySQL database is unavailable.") from None

    os.makedirs(os.path.join(PROJECT_ROOT, "database"), exist_ok=True)
    sqlite_url = f"sqlite:///{DEFAULT_SQLITE_PATH}"
    print(f"[database] Using local database at {DEFAULT_SQLITE_PATH}")
    return create_engine(sqlite_url, connect_args={"check_same_thread": False})

engine = get_database_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    owner_key = Column(String(64), index=True, nullable=True)
    filename = Column(String(255))
    fake_probability = Column(Float)
    prediction = Column(String(10))
    confidence = Column(Float)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

def init_db():
    Base.metadata.create_all(bind=engine)
    # Upgrade existing databases without exposing or deleting old unowned rows.
    with engine.begin() as conn:
        columns = {column["name"] for column in inspect(conn).get_columns("predictions")}
        if "owner_key" not in columns:
            conn.execute(text("ALTER TABLE predictions ADD COLUMN owner_key VARCHAR(64)"))
            next(index for index in PredictionRecord.__table__.indexes
                 if index.name == "ix_predictions_owner_key").create(bind=conn)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()