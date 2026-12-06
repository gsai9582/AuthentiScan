import os
import ssl
from datetime import datetime
from urllib.parse import quote_plus, urlparse, urlunparse, parse_qs, urlencode
from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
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
    needs_ssl = qs.pop("sslmode", [None])[0] in ("require", "verify-ca", "verify-full")
    qs.pop("channel_binding", None)
    clean_query = urlencode(qs, doseq=True)
    new_url = urlunparse(("postgresql+pg8000", parsed.netloc, parsed.path, parsed.params, clean_query, parsed.fragment))
    connect_args = {"ssl_context": ssl.create_default_context()} if needs_ssl else {}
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
        except Exception as e:
            print(f"[database] Note: Could not connect to DATABASE_URL ({e}). Falling back to SQLite.")

    if db_pass:
        mysql_url = f"mysql+mysqlconnector://{db_user}:{quote_plus(db_pass)}@{db_host}:{db_port}/{db_name}"
        try:
            eng = create_engine(mysql_url)
            with eng.connect():
                pass
            print(f"[database] Connected to MySQL database at {db_host}:{db_port}/{db_name}")
            return eng
        except Exception as e:
            print(f"[database] Note: Could not connect to MySQL ({e}). Falling back to SQLite.")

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
    filename = Column(String(255))
    fake_probability = Column(Float)
    prediction = Column(String(10))
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

def init_db():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        count = db.query(PredictionRecord).count()
        if count == 0:
            demo_records = [
                PredictionRecord(
                    filename="sample_real.mp4",
                    fake_probability=0.08,
                    prediction="REAL",
                    confidence=0.92,
                    created_at=datetime.utcnow()
                ),
                PredictionRecord(
                    filename="sample_fake.mp4",
                    fake_probability=0.94,
                    prediction="FAKE",
                    confidence=0.94,
                    created_at=datetime.utcnow()
                )
            ]
            db.add_all(demo_records)
            db.commit()
            print("[database] Seeded initial demo records.")
    except Exception as e:
        print(f"[database] Seeding note: {e}")
    finally:
        db.close()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()