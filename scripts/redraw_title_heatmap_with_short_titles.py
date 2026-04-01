import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 한글 폰트
available = {f.name for f in fm.fontManager.ttflist}
font_name = "AppleGothic" if "AppleGothic" in available else list(available)[0]
plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(".")
DATA_PATH = BASE / "data" / "processed" / "itnews_filtered_v3.csv"
OUT_FIG = BASE / "outputs" / "figures"
OUT_TABLE = BASE / "outputs" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TABLE.mkdir(parents=True, exist_ok=True)

def shorten_title(s: str, max_len: int = 12):
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace('"', "").replace("'", "")
    return s if len(s) <= max_len else s[:max_len] + "…"

df = pd.read_csv(DATA_PATH)
titles = df["title"].fillna("").astype(str).tolist()
valid_titles = [t for t in titles if t.strip()][:20]

short_titles = [shorten_title(t, 12) for t in valid_titles]

# 대응표 저장
mapping_df = pd.DataFrame({
    "label": [f"T{i}" for i in range(1, len(valid_titles)+1)],
    "short_title": short_titles,
    "full_title": valid_titles
})
mapping_df.to_csv(OUT_TABLE / "title_heatmap_label_mapping.csv", index=False, encoding="utf-8-sig")

# 임베딩 및 유사도 계산
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
embeddings = model.encode(valid_titles, convert_to_numpy=True, show_progress_bar=True)
sim = cosine_similarity(embeddings)

# 히트맵 다시 그리기
plt.figure(figsize=(12, 10))
plt.imshow(sim)
plt.colorbar()
plt.title("제목 유사도 히트맵 (짧은 제목 표시)")
plt.xticks(range(len(short_titles)), short_titles, rotation=45, ha="right")
plt.yticks(range(len(short_titles)), short_titles)
plt.tight_layout()
plt.savefig(OUT_FIG / "title_similarity_heatmap_short_titles.png", dpi=200)
plt.close()

print("완료")
print("그림:", OUT_FIG / "title_similarity_heatmap_short_titles.png")
print("대응표:", OUT_TABLE / "title_heatmap_label_mapping.csv")
