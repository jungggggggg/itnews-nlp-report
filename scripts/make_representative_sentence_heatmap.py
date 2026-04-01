import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 경로 설정
# -----------------------------
BASE = Path(".")
DATA_PATH = BASE / "data" / "processed" / "itnews_filtered_v3.csv"
OUT_FIG = BASE / "outputs" / "figures"
OUT_TABLE = BASE / "outputs" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TABLE.mkdir(parents=True, exist_ok=True)

# -----------------------------
# 한글 폰트 설정
# -----------------------------
available = {f.name for f in fm.fontManager.ttflist}
font_name = "AppleGothic" if "AppleGothic" in available else list(available)[0]
plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False

# -----------------------------
# 문장 전처리 함수
# -----------------------------
def split_sentences(text: str):
    if not isinstance(text, str):
        return []
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|[\n\r]+", text)
    return [p.strip() for p in parts if p.strip()]

def normalize_text(s: str):
    s = str(s)
    s = re.sub(r'["“”‘’\'`]+', '', s)
    s = re.sub(r"\[[^\]]*\]|\([^)]+\)", " ", s)
    s = re.sub(r"^[◆▶▷■□※▲△#\-\s]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def is_good_sentence(s: str):
    if len(s) < 15 or len(s) > 120:
        return False
    if s.count("…") >= 2:
        return False
    if re.fullmatch(r"[^\w가-힣]+", s):
        return False
    bad_patterns = ["기자", "무단전재", "저작권자", "연합뉴스", "뉴시스"]
    if any(p in s for p in bad_patterns):
        return False
    return True

def shorten_text(s: str, max_len: int = 14):
    s = normalize_text(s)
    if len(s) <= max_len:
        return s
    return s[:max_len] + "…"

# -----------------------------
# 데이터 로드
# -----------------------------
df = pd.read_csv(DATA_PATH)

if "body" not in df.columns:
    raise ValueError(f"body 컬럼이 없습니다. 현재 컬럼: {df.columns.tolist()}")

title_col = "title" if "title" in df.columns else None

rows = []
seen = set()

for idx, row in df.iterrows():
    title = str(row[title_col]) if title_col else ""
    body = str(row["body"]) if pd.notna(row["body"]) else ""
    sents = split_sentences(body)

    chosen = None
    for s in sents:
        s = normalize_text(s)
        if is_good_sentence(s):
            chosen = s
            break

    if not chosen:
        continue

    norm_key = chosen.lower()
    if norm_key in seen:
        continue
    seen.add(norm_key)

    rows.append({
        "article_index": idx,
        "title": normalize_text(title),
        "sentence": chosen
    })

lead_df = pd.DataFrame(rows)

# 첫 20개 대표 문장 사용
heatmap_df = lead_df.head(20).copy()
labels = [shorten_text(s, 14) for s in heatmap_df["sentence"].tolist()]

# 대응표 저장
mapping_df = pd.DataFrame({
    "index": [f"S{i}" for i in range(1, len(heatmap_df) + 1)],
    "short_label": labels,
    "full_sentence": heatmap_df["sentence"].tolist(),
    "title": heatmap_df["title"].tolist()
})
mapping_df.to_csv(
    OUT_TABLE / "representative_sentence_heatmap_labels.csv",
    index=False,
    encoding="utf-8-sig"
)

# -----------------------------
# 문장 임베딩 + 유사도
# -----------------------------
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
embeddings = model.encode(
    heatmap_df["sentence"].tolist(),
    convert_to_numpy=True,
    show_progress_bar=True
)
sim = cosine_similarity(embeddings)

# -----------------------------
# 히트맵 저장
# -----------------------------
plt.figure(figsize=(12, 10))
plt.imshow(sim)
plt.colorbar()
plt.title("대표 문장 유사도 히트맵")
plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
plt.yticks(range(len(labels)), labels)
plt.tight_layout()
plt.savefig(OUT_FIG / "representative_sentence_similarity_heatmap.png", dpi=200)
plt.close()

print("완료")
print("그림:", OUT_FIG / "representative_sentence_similarity_heatmap.png")
print("대응표:", OUT_TABLE / "representative_sentence_heatmap_labels.csv")
