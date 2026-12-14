import os
import json
import uuid
import shutil
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import init_db, get_db, User, Item, Claim
from auth import (
    validate_college_email_and_extract_id,
    hash_secret,
    verify_secret,
    generate_otp,
    send_email_notification,
    create_access_token,
    get_current_user,
)
from ml_engine import encode_text, encode_image, rank_matches, CAMPUS_ADJACENCY

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="SCK — Spot, Claim, Keep API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


class SignupRequest(BaseModel):
    full_name: str
    roll_number: str = ""
    email: str
    password: str


class VerifyOTPRequest(BaseModel):
    email: str
    otp: str


class LoginRequest(BaseModel):
    email: str
    password: str


class ClaimRequest(BaseModel):
    answer: str


def serialize_item(item: Item, include_embeddings: bool = False):
    data = {
        "id": item.id,
        "item_type": item.item_type,
        "title": item.title,
        "description": item.description,
        "category": item.category,
        "location": item.location,
        "event_date": item.event_date,
        "image_url": item.image_url,
        "handed_to_security": item.handed_to_security,
        "security_desk_note": item.security_desk_note,
        "has_secret_question": bool(item.secret_question),
        "secret_question": item.secret_question,
        "status": item.status,
        "created_at": item.created_at.isoformat(),
        "posted_by": {
            "id": item.owner.id,
            "name": item.owner.full_name,
            "roll_number": item.owner.roll_number,
        },
    }
    if include_embeddings:
        data["image_embedding"] = item.image_embedding
        data["text_embedding"] = item.text_embedding
    return data


# ---------- Auth Routes ----------
@app.post("/api/auth/signup")
def signup(req: SignupRequest, db: Session = Depends(get_db)):
    clean_email, verified_roll = validate_college_email_and_extract_id(req.email, req.roll_number)
    existing = db.query(User).filter(User.email == clean_email).first()

    if existing and existing.is_verified:
        raise HTTPException(status_code=400, detail="Account already exists. Please log in.")

    otp = generate_otp()
    hashed_pw = hash_secret(req.password)

    if existing:
        existing.full_name = req.full_name.strip()
        existing.roll_number = verified_roll
        existing.hashed_password = hashed_pw
        existing.otp_code = otp
    else:
        db.add(User(
            full_name=req.full_name.strip(),
            roll_number=verified_roll,
            email=clean_email,
            hashed_password=hashed_pw,
            otp_code=otp,
            is_verified=False,
        ))
    db.commit()

    send_email_notification(
        clean_email,
        "SCK One-Time Verification OTP",
        f"Hi {req.full_name} ({verified_roll}),\n\nYour SCK (Spot, Claim, Keep) verification OTP is: {otp}\nEnter this once to activate your Vardhaman campus account.",
    )
    return {"message": "OTP sent to your college email.", "email": clean_email, "roll_number": verified_roll}


@app.post("/api/auth/verify-otp")
def verify_otp(req: VerifyOTPRequest, db: Session = Depends(get_db)):
    clean_email = req.email.strip().lower()
    user = db.query(User).filter(User.email == clean_email).first()
    if not user or user.otp_code != req.otp.strip():
        raise HTTPException(status_code=400, detail="Invalid OTP code.")

    user.is_verified = True
    user.otp_code = None
    db.commit()

    token = create_access_token(user.id, user.email)
    return {
        "access_token": token,
        "user": {"id": user.id, "full_name": user.full_name, "roll_number": user.roll_number, "email": user.email},
    }


@app.post("/api/auth/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    clean_email = req.email.strip().lower()
    user = db.query(User).filter(User.email == clean_email).first()
    if not user or not verify_secret(req.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user.is_verified:
        raise HTTPException(status_code=403, detail="Please complete one-time OTP verification first.")

    token = create_access_token(user.id, user.email)
    return {
        "access_token": token,
        "user": {"id": user.id, "full_name": user.full_name, "roll_number": user.roll_number, "email": user.email},
    }


# ---------- Item & Multimodal Matching Routes ----------
@app.get("/api/zones")
def get_zones():
    return {"zones": list(CAMPUS_ADJACENCY.keys())}


@app.get("/api/items")
def list_items(
    item_type: Optional[str] = None,
    location: Optional[str] = None,
    status: str = "OPEN",
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(Item).filter(Item.status == status)
    if item_type in ("LOST", "FOUND"):
        query = query.filter(Item.item_type == item_type)
    if location:
        query = query.filter(Item.location == location)
    items = query.order_by(Item.created_at.desc()).all()
    return {"items": [serialize_item(i) for i in items]}


@app.post("/api/items")
def create_item(
    item_type: str = Form(...),
    title: str = Form(...),
    description: str = Form(...),
    category: str = Form(...),
    location: str = Form(...),
    event_date: str = Form(...),
    handed_to_security: bool = Form(False),
    security_desk_note: Optional[str] = Form(None),
    secret_question: Optional[str] = Form(None),
    secret_answer: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    clean_type = item_type.strip().upper()
    if clean_type not in ("LOST", "FOUND"):
        raise HTTPException(status_code=400, detail="item_type must be LOST or FOUND")

    image_url = None
    image_emb_json = None

    if image and image.filename:
        ext = os.path.splitext(image.filename)[1].lower() or ".jpg"
        filename = f"{uuid.uuid4().hex}{ext}"
        file_path = os.path.join(UPLOAD_DIR, filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        image_url = f"/uploads/{filename}"
        image_emb_json = json.dumps(encode_image(file_path))

    combined_text = f"{title}. {category}. {description}"
    text_emb_json = json.dumps(encode_text(combined_text))

    new_item = Item(
        item_type=clean_type,
        title=title.strip(),
        description=description.strip(),
        category=category.strip(),
        location=location.strip(),
        event_date=event_date.strip(),
        image_url=image_url,
        image_embedding=image_emb_json,
        text_embedding=text_emb_json,
        handed_to_security=handed_to_security,
        security_desk_note=security_desk_note.strip() if security_desk_note else None,
        secret_question=secret_question.strip() if secret_question else None,
        secret_answer_hash=hash_secret(secret_answer) if secret_answer and secret_answer.strip() else None,
        user_id=current_user.id,
    )
    db.add(new_item)
    db.commit()
    db.refresh(new_item)

    opposite_type = "FOUND" if clean_type == "LOST" else "LOST"
    candidates = db.query(Item).filter(Item.item_type == opposite_type, Item.status == "OPEN").all()

    query_dict = serialize_item(new_item, include_embeddings=True)
    candidate_dicts = [serialize_item(c, include_embeddings=True) for c in candidates]
    matches = rank_matches(query_dict, candidate_dicts, top_k=5, min_threshold=0.35)

    clean_matches = []
    for m in matches:
        item_clean = {k: v for k, v in m["item"].items() if not k.endswith("_embedding")}
        clean_matches.append({"item": item_clean, "match_score": m["match_score"], "breakdown": m["breakdown"]})

        if clean_type == "FOUND" and m["match_score"] >= 80.0:
            lost_owner = db.query(User).filter(User.id == item_clean["posted_by"]["id"]).first()
            if lost_owner:
                send_email_notification(
                    lost_owner.email,
                    f"SCK High-Confidence Match ({m['match_score']}%): {new_item.title}",
                    f"Hi {lost_owner.full_name},\n\nAn item matching your lost report ('{item_clean['title']}') was just posted at {new_item.location} with a {m['match_score']}% AI match score!\nLog into SCK to verify and claim it.",
                )

    return {"item": serialize_item(new_item), "instant_matches": clean_matches}


@app.get("/api/items/{item_id}/matches")
def get_item_matches(
    item_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    target = db.query(Item).filter(Item.id == item_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="Item not found")

    opposite_type = "FOUND" if target.item_type == "LOST" else "LOST"
    candidates = db.query(Item).filter(Item.item_type == opposite_type, Item.status == "OPEN").all()

    matches = rank_matches(
        serialize_item(target, include_embeddings=True),
        [serialize_item(c, include_embeddings=True) for c in candidates],
        top_k=5,
        min_threshold=0.35,
    )
    clean_matches = [
        {
            "item": {k: v for k, v in m["item"].items() if not k.endswith("_embedding")},
            "match_score": m["match_score"],
            "breakdown": m["breakdown"],
        }
        for m in matches
    ]
    return {"matches": clean_matches}


# ---------- Anti-Fraud Claim Verification & Handover ----------
@app.post("/api/items/{item_id}/claim")
def claim_item(
    item_id: int,
    req: ClaimRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    item = db.query(Item).filter(Item.id == item_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    if item.user_id == current_user.id:
        raise HTTPException(status_code=400, detail="You cannot claim your own post.")

    if item.secret_answer_hash:
        if not verify_secret(req.answer, item.secret_answer_hash):
            db.add(Claim(item_id=item.id, claimant_id=current_user.id, submitted_answer=req.answer, is_verified=False))
            db.commit()
            raise HTTPException(status_code=403, detail="Incorrect verification answer. Contact details remain locked.")

    db.add(Claim(item_id=item.id, claimant_id=current_user.id, submitted_answer=req.answer, is_verified=True))
    db.commit()

    return {
        "verified": True,
        "message": "Ownership verified! Contact details unlocked.",
        "finder_contact": {
            "name": item.owner.full_name,
            "roll_number": item.owner.roll_number,
            "email": item.owner.email,
            "handed_to_security": item.handed_to_security,
            "security_desk_note": item.security_desk_note,
        },
    }


@app.patch("/api/items/{item_id}/resolve")
def resolve_item(
    item_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    item = db.query(Item).filter(Item.id == item_id).first()
    if not item or item.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Only the original poster can mark this item resolved.")
    item.status = "RESOLVED"
    db.commit()
    return {"message": "Item marked as RESOLVED."}