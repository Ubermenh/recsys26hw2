import numpy as np
import torch
from catboost import CatBoostClassifier
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

REL_COLS = ["cos_gcn", "cos_svd", "cos_txt", "cos_tfidf", "a_pop", "c_pop", "pop_rat"]


def make_rel_labels(pairs, meta, n_samp=60000, seed=42):
    texts = ("passage: " + meta["title"] + " " + meta["content"].str.slice(0, 250)).tolist()
    e5 = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
    e5.max_seq_length = 96
    e5_emb = e5.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    del e5

    sub = pairs.sample(n=min(n_samp, len(pairs)), random_state=seed).copy()
    sub["cos_e5"] = (e5_emb[sub["anchor"].values] * e5_emb[sub["cand"].values]).sum(axis=1)

    q = np.quantile(sub["cos_e5"], 0.65)
    sub["rel_y"] = ((sub["cos_e5"] >= q) | ((sub["cos_e5"] >= q - 0.03) & (sub["cos_tfidf"] >= 0.08))).astype(int)
    return sub


def fit_rel_model(df_lab, seed=42):
    tr, va = train_test_split(df_lab, test_size=0.2, random_state=seed, stratify=df_lab["rel_y"])
    clf = CatBoostClassifier(
        iterations=250,
        depth=6,
        learning_rate=0.07,
        eval_metric="AUC",
        random_seed=seed,
        thread_count=-1,
        verbose=100,
    )
    clf.fit(tr[REL_COLS], tr["rel_y"], eval_set=(va[REL_COLS], va["rel_y"]), use_best_model=True)
    return clf, va


def apply_rel_filter(pairs, clf, thr=0.55):
    df = pairs.copy()
    df["p_rel"] = clf.predict_proba(df[REL_COLS])[:, 1]
    df_f = df[df["p_rel"] >= thr].reset_index(drop=True)
    return df, df_f
