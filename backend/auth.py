import os
import random
import smtplib
from email.message import EmailMessage
from datetime import datetime, timedelta, timezone
import jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from dotenv import load_dotenv
from database import get_db, User

load_dotenv()

ALLOWED_DOMAINS = ("@student.vardhaman.org", "@vardhaman.org")
JWT_SECRET = os.getenv("JWT_SECRET_KEY", "sck_vardhaman_secret_key_2026")
JWT_ALGORITHM = "HS256"
TOKEN_EXPIRE_HOURS = 72

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer_scheme = HTTPBearer()


def hash_secret(plain: str) -> str:
    return pwd_context.hash(plain.strip().lower())


def verify_secret(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain.strip().lower(), hashed)


def validate_college_email_and_extract_id(email: str, fallback_roll: str = "") -> tuple[str, str]:
    clean_email = email.strip().lower()
    if not clean_email.endswith(ALLOWED_DOMAINS):
        raise HTTPException(
            status_code=400,
            detail="Access restricted: use your official Vardhaman email (@student.vardhaman.org or @vardhaman.org).",
        )
    prefix = clean_email.split("@")[0].upper()
    if clean_email.endswith("@student.vardhaman.org"):
        return clean_email, prefix
    return clean_email, (fallback_roll.strip().upper() or f"FACULTY-{prefix}")


def generate_otp() -> str:
    return f"{random.randint(100000, 999999)}"


def send_email_notification(to_email: str, subject: str, body: str):
    smtp_email = os.getenv("SMTP_EMAIL", "")
    smtp_pass = os.getenv("SMTP_APP_PASSWORD", "")
    dev_mode = os.getenv("DEV_MODE_PRINT_OTP", "true").lower() == "true"

    if dev_mode or not smtp_email or "your_gmail" in smtp_email:
        print(f"\n[SCK EMAIL LOG] To: {to_email} | Subject: {subject}\n{body}\n")
        return

    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = f"SCK Campus Lost & Found <{smtp_email}>"
        msg["To"] = to_email
        msg.set_content(body)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(smtp_email, smtp_pass)
            server.send_message(msg)
    except Exception as e:
        print(f"[SMTP FALLBACK] To: {to_email} | {body} (Error: {e})")


def create_access_token(user_id: int, email: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(hours=TOKEN_EXPIRE_HOURS)
    payload = {"sub": str(user_id), "email": email, "exp": expire}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    try:
        payload = jwt.decode(creds.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_id = int(payload["sub"])
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session")

    user = db.query(User).filter(User.id == user_id, User.is_verified == True).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Verified campus account required")
    return user