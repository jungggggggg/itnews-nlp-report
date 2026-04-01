from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from gensim.models import Word2Vec
from kiwipiepy import Kiwi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(".")
DATA_PATH = BASE / "data" / "processed" / "itnews_filtered_v3.csv"
OUT_TABLE = BASE / "outputs" / "tables"
OUT_FIG = BASE / "outputs" / "figures"

OUT_TABLE.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "기자", "연합뉴스", "뉴시스", "사진", "제공", "뉴스", "기사", "지난", "이번",
    "관련", "통해", "위해", "이날", "오전", "오후", "가운데", "등", "더", "것",
    "수", "명", "전", "후", "내", "중", "서", "씨", "및"
}

NOUN_TAGS = {"NNG", "NNP", "NP", "SL"}

def detect_columns(df: pd.DataFrame):
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    title_candidates = ["title", "article_title", "headline", "subject", "제목"]
    body_candidates = ["content", "body", "text", "article", "contents", "본문"]

    title_col = next((lower_map[c] for c in title_candidates if c in lower_map), None)
    body_col = next((lower_map[c] for c in body_candidates if c in lower_map), None)

    obj_cols = [c for c in cols if df[c].dtype == "object"]

    if body_col is None:
        ranked = []
        for c in obj_cols:
            s = df[c].fillna("").astype(str)
            avg_len = s.str.len().mean()
            ranked.append((c, avg_len))
        ranked.sort(key=lambda x: x[1], reverse=True)
        for c, avg_len in ranked:
            if avg_len >= 30 and c != title_col:
                body_col = c
                break

    if title_col is None:
        ranked = []
        for c in obj_cols:
            s = df[c].fillna("").astype(str)
            avg_len = s.str.len().mean()
            ranked.append((c, avg_len))
        ranked.sort(key=lambda x: x[1])
        for c, avg_len in ranked:
            if 5 <= avg_len <= 150 and c != body_col:
                title_col = c
                break

    if body_col is None and title_col is None:
        raise ValueError(f"텍스트 컬럼을 찾지 못했습니다. 현재 컬럼: {cols}")

    return title_col, body_col

def split_sentences(text: str):
    if not isinstance(text, str):
        return []
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|[\n\r]+", text)
    return [p.strip() for p in parts if p.strip()]

def clean_token(token: str):
    token = token.strip().lower()
    token = re.sub(r"[^0-9a-z가-힣]+", "", token)
    return token

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} 파일이 없습니다.")

    df = pd.read_csv(DATA_PATH)
    title_col, body_col = detect_columns(df)

    df["__title__"] = df[title_col].fillna("").astype(str) if title_col else ""
    df["__body__"] = df[body_col].fillna("").astype(str) if body_col else ""
    df["__text__"] = (df["__title__"] + " " + df["__body__"]).str.strip()

    df = df[df["__text__"].str.len() > 0].reset_index(drop=True)

    kiwi = Kiwi()

    article_count = len(df)
    total_sentence_count = 0
    total_eojeol_count = 0
    total_token_count = 0
    total_noun_count = 0

    noun_counter = Counter()
    sentence_tokens = []
    article_rows = []

    for idx, row in df.iterrows():
        text = row["__text__"]
        sentences = split_sentences(text)
        if not sentences:
            sentences = [text]

        article_sentence_count = len(sentences)
        article_eojeol_count = len(text.split())

        total_sentence_count += article_sentence_count
        total_eojeol_count += article_eojeol_count

        for sent in sentences:
            morphs = kiwi.tokenize(sent)
            total_token_count += len(morphs)

            nouns = []
            for m in morphs:
                if m.tag in NOUN_TAGS:
                    tok = clean_token(m.form)
                    if len(tok) >= 2 and tok not in STOPWORDS:
                        nouns.append(tok)

            total_noun_count += len(nouns)
            noun_counter.update(nouns)

            if len(nouns) >= 2:
                sentence_tokens.append(nouns)

        article_rows.append({
            "article_index": idx,
            "title": row["__title__"],
            "sentence_count": article_sentence_count,
            "eojeol_count": article_eojeol_count,
        })

    unique_noun_count = len(noun_counter)

    summary_df = pd.DataFrame([{
        "article_count": article_count,
        "sentence_count": total_sentence_count,
        "eojeol_count": total_eojeol_count,
        "token_count": total_token_count,
        "noun_count": total_noun_count,
        "unique_noun_count": unique_noun_count,
        "title_column": title_col,
        "body_column": body_col,
    }])
    summary_df.to_csv(OUT_TABLE / "corpus_summary.csv", index=False, encoding="utf-8-sig")

    article_stats_df = pd.DataFrame(article_rows)
    article_stats_df.to_csv(OUT_TABLE / "article_stats.csv", index=False, encoding="utf-8-sig")

    noun_top_df = pd.DataFrame(noun_counter.most_common(50), columns=["noun", "freq"])
    noun_top_df.to_csv(OUT_TABLE / "noun_top50.csv", index=False, encoding="utf-8-sig")

    top20 = noun_counter.most_common(20)
    if top20:
        plt.figure(figsize=(12, 6))
        words = [w for w, _ in top20]
        freqs = [f for _, f in top20]
        plt.bar(words, freqs)
        plt.xticks(rotation=45, ha="right")
        plt.title("Top 20 Nouns in IT News Corpus")
        plt.tight_layout()
        plt.savefig(OUT_FIG / "top20_nouns.png", dpi=200)
        plt.close()

    filtered_sentences = [tokens for tokens in sentence_tokens if len(tokens) >= 2]
    if len(filtered_sentences) >= 10:
        w2v = Word2Vec(
            sentences=filtered_sentences,
            vector_size=100,
            window=5,
            min_count=2,
            workers=4,
            sg=1,
            epochs=30,
            seed=42,
        )

        query_words = [w for w, _ in noun_counter.most_common(10) if w in w2v.wv]
        sim_rows = []
        for qw in query_words[:7]:
            for sim_word, score in w2v.wv.most_similar(qw, topn=10):
                sim_rows.append({
                    "query_word": qw,
                    "similar_word": sim_word,
                    "similarity": round(float(score), 4),
                })

        sim_df = pd.DataFrame(sim_rows)
        sim_df.to_csv(OUT_TABLE / "word_similarity_top10.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=["query_word", "similar_word", "similarity"]).to_csv(
            OUT_TABLE / "word_similarity_top10.csv", index=False, encoding="utf-8-sig"
        )

    top_vocab = set([w for w, _ in noun_counter.most_common(80)])
    pair_counter = Counter()

    for tokens in filtered_sentences:
        unique_tokens = sorted(set([t for t in tokens if t in top_vocab]))
        if 2 <= len(unique_tokens) <= 12:
            for a, b in combinations(unique_tokens, 2):
                pair_counter[(a, b)] += 1

    edge_rows = []
    for (a, b), freq in pair_counter.most_common(150):
        edge_rows.append({"source": a, "target": b, "weight": freq})
    edge_df = pd.DataFrame(edge_rows)
    edge_df.to_csv(OUT_TABLE / "cooccurrence_edges_top150.csv", index=False, encoding="utf-8-sig")

    if not edge_df.empty:
        G = nx.Graph()
        for _, r in edge_df.head(60).iterrows():
            G.add_edge(r["source"], r["target"], weight=r["weight"])

        plt.figure(figsize=(12, 10))
        pos = nx.spring_layout(G, seed=42, k=0.8)
        weights = [G[u][v]["weight"] for u, v in G.edges()]
        nx.draw_networkx(
            G, pos,
            with_labels=True,
            font_size=8,
            node_size=900,
            width=[max(1.0, w * 0.15) for w in weights]
        )
        plt.title("Word Co-occurrence Network")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(OUT_FIG / "cooccurrence_network.png", dpi=200)
        plt.close()

    titles = df["__title__"].fillna("").astype(str).tolist()
    valid_title_idx = [i for i, t in enumerate(titles) if len(t.strip()) > 0]
    valid_titles = [titles[i] for i in valid_title_idx]

    if len(valid_titles) >= 2:
        model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        embeddings = model.encode(valid_titles, convert_to_numpy=True, show_progress_bar=True)
        sim = cosine_similarity(embeddings)

        pairs = []
        n = len(valid_titles)
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append({
                    "idx1": valid_title_idx[i],
                    "idx2": valid_title_idx[j],
                    "title1": valid_titles[i],
                    "title2": valid_titles[j],
                    "similarity": float(sim[i, j]),
                })

        pairs_df = pd.DataFrame(pairs).sort_values("similarity", ascending=False).head(30)
        pairs_df.to_csv(OUT_TABLE / "title_similarity_top30.csv", index=False, encoding="utf-8-sig")

        sample_titles = valid_titles[:20]
        sample_emb = embeddings[:20]
        sample_sim = cosine_similarity(sample_emb)

        plt.figure(figsize=(10, 8))
        plt.imshow(sample_sim)
        plt.colorbar()
        plt.title("Title Similarity Heatmap (first 20 titles)")
        plt.xticks(range(len(sample_titles)), [f"T{i+1}" for i in range(len(sample_titles))], rotation=90)
        plt.yticks(range(len(sample_titles)), [f"T{i+1}" for i in range(len(sample_titles))])
        plt.tight_layout()
        plt.savefig(OUT_FIG / "title_similarity_heatmap.png", dpi=200)
        plt.close()
    else:
        pd.DataFrame(columns=["idx1", "idx2", "title1", "title2", "similarity"]).to_csv(
            OUT_TABLE / "title_similarity_top30.csv", index=False, encoding="utf-8-sig"
        )

    print("\n=== 완료 ===")
    print(f"기사 수: {article_count}")
    print(f"문장 수: {total_sentence_count}")
    print(f"어절 수: {total_eojeol_count}")
    print(f"토큰 수: {total_token_count}")
    print(f"명사 수: {total_noun_count}")
    print(f"고유 명사 수: {unique_noun_count}")
    print(f"제목 컬럼: {title_col}")
    print(f"본문 컬럼: {body_col}")
    print("\n결과 저장 위치:")
    print(f" - 표: {OUT_TABLE}")
    print(f" - 그림: {OUT_FIG}")

if __name__ == "__main__":
    main()
