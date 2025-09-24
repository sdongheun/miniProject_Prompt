# recommender.py
# 공용 엔진: Gemini로 자유 조합 생성 + (AI/외부API) 영양계산 + 필터링 + 최근중복회피 + 쿠팡링크

from __future__ import annotations
import json, os, random, time, re
from typing import List, Dict, Tuple, Any
from urllib.parse import quote

# 선택: 외부 영양 API 호출용
try:
    import requests
except Exception:
    requests = None  # 없으면 자동 비활성화

# 선택: Google Gemini
try:
    import google.generativeai as genai
except Exception:
    genai = None

# --- 경로/설정 ---
ROOT = os.path.dirname(__file__)
DATA_PATH = os.path.join(ROOT, "data.json")
NUTRITION_CACHE_PATH = os.path.join(ROOT, ".nutrition_cache.json")

USE_GEMINI = True
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-2.5-flash")

# 외부 영양 API (Edamam) - 옵션
USE_EDAMAM = True
EDAMAM_APP_ID = os.environ.get("EDAMAM_APP_ID")
EDAMAM_APP_KEY = os.environ.get("EDAMAM_APP_KEY")

# 최근 중복 회피(동적 윈도우의 최대값 상한)
MAX_RECENT_DEFAULT = 6


# --- 알레르겐 매핑(재료명 -> 알레르기 태그) ---
INGREDIENT_ALLERGENS: Dict[str, List[str]] = {
    "계란": ["계란"],
    "우유": ["우유"],
    "그릭요거트": ["우유"],
    "치즈": ["우유"],
    "요거트": ["우유"],
    "두유": ["대두"],
    "두부": ["대두"],
    "땅콩": ["견과류"],
    "아몬드": ["견과류"],
    "호두": ["견과류"],
    "새우": ["갑각류"],
    "게": ["갑각류"],
    "조개": ["조개"],
    # 필요시 점진적으로 확장
}


# ---------- 공용 유틸 ----------
def load_user_profile(path: str = DATA_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        prof = json.load(f)

    # 기본값/정규화
    prof.setdefault("allergies", [])
    prof.setdefault("diet_pref", [])
    prof.setdefault("meal_style", None)  # 간단/든든 (없으면 meal별로 기본 처리)
    prof.setdefault("weight_kg", None)
    prof.setdefault("target_weight_kg", None)
    prof.setdefault("exercise_level", None)

    # 문자열로 들어오면 리스트화
    if isinstance(prof["allergies"], str):
        prof["allergies"] = [prof["allergies"]]
    if isinstance(prof["diet_pref"], str):
        prof["diet_pref"] = [prof["diet_pref"]]

    return prof


def _recent_file(meal: str) -> str:
    return os.path.join(ROOT, f".recent_{meal}.json")


def _recent_key(profile: Dict[str, Any], meal: str) -> str:
    prefs = profile.get("diet_pref", [])
    style = profile.get("meal_style") or ""
    return f"{meal}|{style}|{','.join(sorted(prefs))}"


def load_recent(path: str) -> Dict[str, List[str]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {"__default__": data}  # 이전 포맷 호환
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_recent(path: str, cache: Dict[str, List[str]]) -> None:
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def coupang_links_for_ingredients(ingredients: List[str]) -> List[str]:
    base = "https://www.coupang.com/np/search?q="
    return [f"{base}{quote(ing)}" for ing in ingredients]


# Coupang meal-kit search link for dish name
def coupang_mealkit_link(dish_name: str) -> str:
    # e.g., "김치찌개" -> search for "김치찌개 밀키트"
    base = "https://www.coupang.com/np/search?q="
    query = f"{dish_name} 밀키트"
    return f"{base}{quote(query)}"


# ---------- Gemini ----------
def get_gemini_client():
    """
    Returns (model, err). Uses env var GEMINI_API_KEY.
    """
    if not USE_GEMINI:
        return None, "USE_GEMINI is False"
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None, "GEMINI_API_KEY not set"
    if genai is None:
        return (
            None,
            "google-generativeai not installed (pip install google-generativeai)",
        )
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        return model, None
    except Exception as e:
        return None, f"Gemini init failed: {e}"


def _default_style_for_meal(meal: str) -> str:
    # meal_style이 비어있을 때 기본값
    if meal == "breakfast":
        return "간단"
    if meal == "lunch":
        return "든든"
    if meal == "dinner":
        return "든든"
    return "간단"


def ai_make_prompt(profile: Dict[str, Any], meal: str) -> str:
    diet_prefs = ", ".join(profile.get("diet_pref", [])) or "제한없음"
    allergies = ", ".join(profile.get("allergies", [])) or "없음"
    style = profile.get("meal_style") or _default_style_for_meal(meal)
    weight = profile.get("weight_kg")
    target = profile.get("target_weight_kg")

    goal_hint = ""
    if weight and target:
        if target < weight:
            goal_hint = (
                "감량 목표에 맞춰 단백질 비중을 높이고 총 칼로리는 적정 수준으로."
            )
        elif target > weight:
            goal_hint = (
                "증량 목표에 맞춰 총 칼로리를 충분히 확보하고 단백질을 적절히 높여라."
            )

    meal_ko = {"breakfast": "아침", "lunch": "점심", "dinner": "저녁"}.get(meal, "식사")

    return f"""
너는 한국어로 된 {meal_ko} 식단 추천을 만드는 영양 코치야.
반드시 **JSON 배열**만 출력해. 다른 문장/주석/설명 금지.

제약:
- 각 항목 스키마:
  {{
    "base_name": "문자열",
    "items": [ ["재료명","수량","단위","calories","carbs_g","protein_g","fat_g"], ... ],  // 단위: "g" 또는 "ea"
    "tags": ["일반식"|"샐러드"|"다이어트 도시락"|"고단백 저탄수식" ...],
    "meal_style": "간단"|"든든"
  }}
- 알레르기 재료 배제: [{allergies}]
- 선호 식단 태그에 맞춰 추천: [{diet_prefs}]
- meal_style은 "{style}" 중심으로 하되, 현실적인 {meal_ko} 구성을 5~8개 생성
- 각 재료별 칼로리/탄/단/지 값은 현실적인 범위로 추정하고, 수량에 맞게 환산하여 기입
- {goal_hint}
- 예시는 금지. 최종 JSON만 반환.
""".strip()


def ai_fetch_templates(profile: Dict[str, Any], meal: str):
    model, err = get_gemini_client()
    if not model:
        return None, err
    try:
        prompt = ai_make_prompt(profile, meal)
        resp = model.generate_content(prompt)
        text = (
            resp.candidates[0].content.parts[0].text if resp and resp.candidates else ""
        )
        # ```json ... ``` 형태도 대비
        m = re.search(r"\[\s*\{.*?\}\s*\]", text, re.S)
        raw = m.group(0) if m else text.strip()
        data = json.loads(raw)
        return data, None
    except Exception as e:
        return None, f"Gemini call/parse failed: {e}"


# ---------- 영양 계산(옵션: Edamam) ----------
def _load_nutri_cache() -> Dict[str, Any]:
    try:
        with open(NUTRITION_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_nutri_cache(d: Dict[str, Any]) -> None:
    try:
        with open(NUTRITION_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def edamam_lookup(line: str):
    if not (USE_EDAMAM and EDAMAM_APP_ID and EDAMAM_APP_KEY and requests):
        return None
    try:
        url = "https://api.edamam.com/api/nutrition-data"
        params = {"app_id": EDAMAM_APP_ID, "app_key": EDAMAM_APP_KEY, "ingr": line}
        r = requests.get(url, params=params, timeout=8)
        if r.status_code != 200:
            return None
        data = r.json()
        kcal = float(data.get("calories") or 0)
        tn = data.get("totalNutrients") or {}
        carbs = float((tn.get("CHOCDF") or {}).get("quantity") or 0)
        protein = float((tn.get("PROCNT") or {}).get("quantity") or 0)
        fat = float((tn.get("FAT") or {}).get("quantity") or 0)
        return {"calories": kcal, "carbs_g": carbs, "protein_g": protein, "fat_g": fat}
    except Exception:
        return None


def coerce_item_macros(
    name: str, qty: float, unit: str, ai_macros: Dict[str, Any] | None
):
    # 1) AI가 준 수치 우선(수량 반영 가정)
    if ai_macros and all(
        k in ai_macros for k in ("calories", "carbs_g", "protein_g", "fat_g")
    ):
        try:
            return {
                "calories": float(ai_macros["calories"]),
                "carbs_g": float(ai_macros["carbs_g"]),
                "protein_g": float(ai_macros["protein_g"]),
                "fat_g": float(ai_macros["fat_g"]),
            }
        except Exception:
            pass
    # 2) 외부 API 조회 (캐시 사용)
    cache = _load_nutri_cache()
    key = f"{qty}{unit}:{name}"
    if key in cache:
        return cache[key]
    info = edamam_lookup(f"{qty}{unit} {name}")
    if info:
        cache[key] = info
        _save_nutri_cache(cache)
        return info
    # 3) 실패 시 0으로 안전 처리
    return {"calories": 0.0, "carbs_g": 0.0, "protein_g": 0.0, "fat_g": 0.0}


# ---------- 템플릿 정규화/빌드 ----------
def template_allergens(tpl: Dict[str, Any]) -> List[str]:
    alls = set()
    for name, _, _, _ in tpl["items"]:
        for a in INGREDIENT_ALLERGENS.get(name, []):
            alls.add(a)
    return list(alls)


def build_item_from_template(tpl: Dict[str, Any]) -> Dict[str, Any]:
    total = {"calories": 0.0, "carbs_g": 0.0, "protein_g": 0.0, "fat_g": 0.0}
    for name, qty, unit, ai_macros in tpl["items"]:
        m = coerce_item_macros(name, qty, unit, ai_macros)
        for k in total:
            total[k] += m[k]

    # 표기용 이름: AI가 준 base_name을 우선 사용, 없으면 재료 조합으로 대체
    base = tpl.get("base_name")
    if isinstance(base, str) and base.strip():
        disp_name = base.strip()
    else:
        parts = []
        for name, qty, unit, _ in tpl["items"]:
            parts.append(f"{name} {int(qty)}{'개' if unit=='ea' else 'g'}")
        disp_name = " + ".join(parts)

    return {
        "name": disp_name,
        "calories": int(round(total["calories"])),
        "carbs_g": round(total["carbs_g"], 1),
        "protein_g": round(total["protein_g"], 1),
        "fat_g": round(total["fat_g"], 1),
        "tags": tpl.get("tags", []),
        "meal_style": tpl.get("meal_style"),
        "ingredients": [name for name, _, _, _ in tpl["items"]],
        "allergens": template_allergens(tpl),
    }


def normalize_ai_templates(data: Any, profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    입력: Gemini가 준 JSON 배열
    출력: 내부 템플릿 포맷 {base_name, items[(name, qty, unit, ai_macros)], tags, meal_style}
    """
    if not isinstance(data, list):
        return []
    banned = set(a.lower() for a in profile.get("allergies", []))
    ok = []
    for obj in data:
        try:
            base = str(obj.get("base_name") or "").strip()
            tags = obj.get("tags") or []
            style = obj.get("meal_style") or profile.get("meal_style") or "간단"
            items = obj.get("items") or []
            norm_items = []
            hit_allergy = False

            for entry in items:
                # ["재료", qty, "g|ea"]  OR  ["재료", qty, "g|ea", cal, carbs_g, protein_g, fat_g]
                if not isinstance(entry, (list, tuple)) or len(entry) not in (3, 7):
                    continue
                name, qty, unit = entry[0], entry[1], str(entry[2]).lower().strip()
                name = str(name).strip()
                try:
                    qty_val = float(qty)
                except Exception:
                    continue
                if qty_val <= 0:
                    continue
                if unit not in ("g", "ea"):
                    continue

                ai_macros = None
                if len(entry) == 7:
                    try:
                        ai_macros = {
                            "calories": float(entry[3]),
                            "carbs_g": float(entry[4]),
                            "protein_g": float(entry[5]),
                            "fat_g": float(entry[6]),
                        }
                    except Exception:
                        ai_macros = None

                mapped = set(a.lower() for a in INGREDIENT_ALLERGENS.get(name, []))
                if banned & mapped or any(a in name.lower() for a in banned):
                    hit_allergy = True
                    break

                norm_items.append((name, qty_val, unit, ai_macros))

            if hit_allergy or not norm_items:
                continue

            if not base:
                parts = [
                    f"{n} {int(q)}{'개' if u=='ea' else 'g'}"
                    for n, q, u, _ in norm_items
                ]
                base = " + ".join(parts)

            ok.append(
                {
                    "base_name": base,
                    "items": norm_items,
                    "tags": tags,
                    "meal_style": style,
                }
            )
        except Exception:
            continue
    return ok


# ---------- 필터 & 선택 ----------
def has_allergen(item: Dict[str, Any], user_allergies: List[str]) -> bool:
    lowers = set(a.lower() for a in user_allergies)
    if not lowers:
        return False
    for a in item.get("allergens", []):
        if a.lower() in lowers:
            return True
    for ing in item.get("ingredients", []):
        if any(a in ing.lower() for a in lowers):
            return True
    return False


def diet_matches(item_tags: List[str], user_prefs: List[str]) -> bool:
    return True if not user_prefs else any(t in item_tags for t in user_prefs)


def style_matches(item_style: str, user_style: str | None) -> bool:
    return True if not user_style else (item_style == user_style)


def generate_candidates(profile: Dict[str, Any], meal: str) -> List[Dict[str, Any]]:
    ai_data, err = ai_fetch_templates(profile, meal)
    if ai_data:
        ai_norm = normalize_ai_templates(ai_data, profile)
        if ai_norm:
            return [build_item_from_template(tpl) for tpl in ai_norm]
    return []  # AI 실패 시 빈 목록


def pick_items(
    profile: Dict[str, Any], meal: str, count: int = 1
) -> List[Dict[str, Any]]:
    # 스타일 기본값 보정
    style = profile.get("meal_style") or _default_style_for_meal(meal)

    BASE = generate_candidates(profile, meal)

    pool = [
        it
        for it in BASE
        if not has_allergen(it, profile.get("allergies", []))
        and diet_matches(it.get("tags", []), profile.get("diet_pref", []))
        and style_matches(it.get("meal_style"), style)
    ]

    # 최근 중복 회피
    recent_path = _recent_file(meal)
    cache = load_recent(recent_path)
    rkey = _recent_key(profile, meal)
    recent_list = cache.get(rkey, [])

    max_recent = max(3, min(MAX_RECENT_DEFAULT, max(0, len(pool) - 1)))
    fresh_pool = [it for it in pool if it["name"] not in recent_list]

    while not fresh_pool and recent_list:
        recent_list = recent_list[:-1]
        fresh_pool = [it for it in pool if it["name"] not in recent_list]

    rng = random.Random(time.time_ns())
    rng.shuffle(fresh_pool)

    chosen = fresh_pool[:count]

    if chosen:
        new_names = [it["name"] for it in chosen]
        recent_list = new_names + [n for n in recent_list if n not in new_names]
        cache[rkey] = recent_list[:max_recent]
        save_recent(recent_path, cache)

    return chosen


def to_output(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for it in items:
        out.append(
            {
                "name": it["name"],
                "calories": it["calories"],
                "carbs_g": it["carbs_g"],
                "protein_g": it["protein_g"],
                "fat_g": it["fat_g"],
                "links": {
                    "meal_kit": coupang_mealkit_link(it["name"]),
                    "ingredients": coupang_links_for_ingredients(it["ingredients"]),
                },
            }
        )
    return out


# ---------- 외부 인터페이스 ----------
def recommend(meal: str = "breakfast", count: int = 1) -> List[Dict[str, Any]]:
    """
    meal: "breakfast" | "lunch" | "dinner"
    반환: [{name, calories, carbs_g, protein_g, fat_g, links[]}, ...]
    """
    profile = load_user_profile(DATA_PATH)
    items = pick_items(profile, meal=meal, count=count)
    return to_output(items)


# 디버그 실행용
if __name__ == "__main__":
    import sys

    meal = "breakfast"
    if len(sys.argv) > 1:
        meal = sys.argv[1]
    result = recommend(meal=meal, count=1)
    print(json.dumps(result, ensure_ascii=False, indent=2))
