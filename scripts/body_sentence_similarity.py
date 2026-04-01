from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(".")
DATA_PATH = BASE / "data" / "processed" / "itnews_filtered_v3.csv"
OUT_TABLE = BASE / "outputs" / "tables"
OUT_TABLE.mkdir(parents=True, exist_ok=True)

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

def main():
    df = pd.read_csv(DATA_PATH)

    title_col = "title" if "title" in df.columns else None
    body_col = "body" if "body" in df.columns else None
    if body_col is None:
        raise ValueError(f"body 컬럼이 없습니다. 현재 컬럼: {df.columns.tolist()}")

    rows = []
    seen = set()

    for idx, row in df.iterrows():
        title = str(row[title_col]) if title_col else ""
        body = str(row[body_col]) if pd.notna(row[body_col]) else ""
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

    sent_df = pd.DataFrame(rows)
    sent_df.to_csv(OUT_TABLE / "lead_sentences.csv", index=False, encoding="utf-8-sig")

    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = model.encode(sent_df["sentence"].tolist(), convert_to_numpy=True, show_progress_bar=True)

    sim = cosine_similarity(embeddings)

    pairs = []
    n = len(sent_df)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim[i, j])
            if score >= 0.80 and score < 0.995:
                pairs.append({
                    "idx1": int(sent_df.iloc[i]["article_index"]),
                    "idx2": int(sent_df.iloc[j]["article_index"]),
                    "title1": sent_df.iloc[i]["title"],
                    "title2": sent_df.iloc[j]["title"],
                    "sentence1": sent_df.iloc[i]["sentence"],
                    "sentence2": sent_df.iloc[j]["sentence"],
                    "similarity": score
                })

    pairs_df = pd.DataFrame(pairs).sort_values("similarity", ascending=False).head(30)
    pairs_df.to_csv(OUT_TABLE / "lead_sentence_similarity_top30.csv", index=False, encoding="utf-8-sig")

    print("완료")
    print(f"사용한 대표 문장 수: {len(sent_df)}")
    print("저장 파일:")
    print(" - outputs/tables/lead_sentences.csv")
    print(" - outputs/tables/lead_sentence_similarity_top30.csv")

if __name__ == "__main__":
    main()
