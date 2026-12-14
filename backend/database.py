import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Boolean, DateTime, Text, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./sck_campus.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    roll_number = Column(String(40), nullable=False)
    email = Column(String(160), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    otp_code = Column(String(6), nullable=True)
    is_verified = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    items = relationship("Item", back_populates="owner")


class Item(Base):
    __tablename__ = "items"

    id = Column(Integer, primary_key=True, index=True)
    item_type = Column(String(10), index=True, nullable=False)  # "LOST" or "FOUND"
    title = Column(String(150), nullable=False)
    description = Column(Text, nullable=False)
    category = Column(String(60), nullable=False)
    location = Column(String(100), nullable=False)
    event_date = Column(String(20), nullable=False)  # YYYY-MM-DD
    image_url = Column(String(255), nullable=True)

    image_embedding = Column(Text, nullable=True)
    text_embedding = Column(Text, nullable=True)

    handed_to_security = Column(Boolean, default=False)
    security_desk_note = Column(String(150), nullable=True)
    secret_question = Column(String(255), nullable=True)
    secret_answer_hash = Column(String(255), nullable=True)

    status = Column(String(20), default="OPEN")  # "OPEN" or "RESOLVED"
    created_at = Column(DateTime, default=datetime.utcnow)

    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    owner = relationship("User", back_populates="items")


class Claim(Base):
    __tablename__ = "claims"

    id = Column(Integer, primary_key=True, index=True)
    item_id = Column(Integer, ForeignKey("items.id"), nullable=False)
    claimant_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    submitted_answer = Column(String(255), nullable=False)
    is_verified = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()