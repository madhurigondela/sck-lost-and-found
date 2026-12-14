import json
import math
from datetime import datetime
from typing import List, Optional, Dict, Any
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

print("Loading CLIP multimodal model (clip-ViT-B-32)...")
clip_model = SentenceTransformer("clip-ViT-B-32")
print("CLIP model ready.")

CAMPUS_ADJACENCY = {
    "Library": {"Block 1 (Admin)", "Block 2", "Canteen", "Mini Auditorium"},
    "Mini Auditorium": {"Library", "Block 1 (Admin)", "Main Auditorium", "Garden Area"},
    "Main Auditorium": {"Mini Auditorium", "Student Activity Center (SAC)", "Main Gate"},
    "Block 1 (Admin)": {"Library", "Mini Auditorium", "Block 2", "Main Gate", "Garden Area"},
    "Block 2": {"Block 1 (Admin)", "Block 3", "Library", "Garden Area"},
    "Block 3": {"Block 2", "Block 4", "Labs & Workshops", "Garden Area"},
    "Block 4": {"Block 3", "Block 5", "Student Activity Center (SAC)"},
    "Block 5": {"Block 4", "Hostel Zone"},
    "Garden Area": {"Block 1 (Admin)", "Block 2", "Block 3", "Mini Auditorium", "Canteen", "Refreshments", "Main Gate"},
    "Labs & Workshops": {"Block 3", "Bus Bay & Parking"},
    "Canteen": {"Library", "Garden Area", "Refreshments", "Student Activity Center (SAC)", "Sports Complex"},
    "Refreshments": {"Canteen", "Garden Area", "Student Activity Center (SAC)", "Sports Complex"},
    "Student Activity Center (SAC)": {"Canteen", "Refreshments", "Block 4", "Main Auditorium"},
    "Hostel Zone": {"Block 5", "Sports Complex"},
    "Sports Complex": {"Canteen", "Refreshments", "Hostel Zone"},
    "Main Gate": {"Block 1 (Admin)", "Main Auditorium", "Garden Area", "Bus Bay & Parking"},
    "Bus Bay & Parking": {"Main Gate", "Labs & Workshops"},
}


def encode_text(text: str) -> List[float]:
    if not text or not text.strip():
        return []
    emb = clip_model.encode(text.strip(), normalize_embeddings=True)
    return emb.tolist()


def encode_image(image_path: str) -> List[float]:
    img = Image.open(image_path).convert("RGB")
    emb = clip_model.encode(img, normalize_embeddings=True)
    return emb.tolist()


def cosine_sim(vec_a: Optional[List[float]], vec_b: Optional[List[float]]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    score = float(np.dot(a, b))
    return max(0.0, min(1.0, score))


def compute_location_score(loc_a: str, loc_b: str) -> float:
    if not loc_a or not loc_b:
        return 0.5
    if loc_a == loc_b:
        return 1.0
    if loc_b in CAMPUS_ADJACENCY.get(loc_a, set()):
        return 0.55
    return 0.15


def compute_date_score(lost_date_str: str, found_date_str: str) -> float:
    try:
        d_lost = datetime.strptime(lost_date_str[:10], "%Y-%m-%d")
        d_found = datetime.strptime(found_date_str[:10], "%Y-%m-%d")
    except ValueError:
        return 0.5

    diff_days = (d_found - d_lost).days
    if diff_days < -1:
        return 0.05
    return math.exp(-0.1 * abs(diff_days))


def rank_matches(
    query_item: Dict[str, Any],
    candidate_items: List[Dict[str, Any]],
    top_k: int = 5,
    min_threshold: float = 0.35,
) -> List[Dict[str, Any]]:
    q_img_emb = json.loads(query_item["image_embedding"]) if query_item.get("image_embedding") else None
    q_txt_emb = json.loads(query_item["text_embedding"]) if query_item.get("text_embedding") else None

    results = []
    for cand in candidate_items:
        c_img_emb = json.loads(cand["image_embedding"]) if cand.get("image_embedding") else None
        c_txt_emb = json.loads(cand["text_embedding"]) if cand.get("text_embedding") else None

        # 1. Visual & Cross-Modal Similarity (50%)
        if q_img_emb and c_img_emb:
            vis_score = cosine_sim(q_img_emb, c_img_emb)
        elif q_txt_emb and c_img_emb:
            vis_score = min(1.0, cosine_sim(q_txt_emb, c_img_emb) * 2.2)
        elif q_img_emb and c_txt_emb:
            vis_score = min(1.0, cosine_sim(q_img_emb, c_txt_emb) * 2.2)
        else:
            vis_score = cosine_sim(q_txt_emb, c_txt_emb)

        # 2. Text Semantic Similarity (25%)
        txt_score = cosine_sim(q_txt_emb, c_txt_emb)

        # 3. Campus Zone Proximity (15%)
        loc_score = compute_location_score(query_item["location"], cand["location"])

        # 4. Date Timeline Score (10%)
        if query_item["item_type"] == "LOST":
            date_score = compute_date_score(query_item["event_date"], cand["event_date"])
        else:
            date_score = compute_date_score(cand["event_date"], query_item["event_date"])

        total_score = (0.50 * vis_score) + (0.25 * txt_score) + (0.15 * loc_score) + (0.10 * date_score)

        if total_score >= min_threshold:
            results.append({
                "item": cand,
                "match_score": round(total_score * 100, 1),
                "breakdown": {
                    "visual_cross_modal": round(vis_score * 100, 1),
                    "text_similarity": round(txt_score * 100, 1),
                    "location_match": round(loc_score * 100, 1),
                    "date_proximity": round(date_score * 100, 1),
                },
            })

    results.sort(key=lambda x: x["match_score"], reverse=True)
    return results[:top_k]