import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

ATTR_COLS = ["cos_gcn", "cos_svd", "cos_txt", "cos_tfidf", "p_rel", "a_pop", "c_pop", "c_ctr", "pop_rat"]


def make_attract_data(splits, pairs_f, it2idx, split_name="attr", max_anc=15, seed=42):
    rng = np.random.default_rng(seed)
    by_a = {a: g for a, g in pairs_f.groupby("anchor")}

    parts = []
    gid = 0
    for uid, d in splits.items():
        ancs = [it2idx[k] for k, v in d["hist"].items() if v == 1 and k in it2idx]
        tmap = {it2idx[k]: v for k, v in d[split_name].items() if k in it2idx}
        if not ancs or not tmap:
            continue

        if len(ancs) > max_anc:
            ancs = list(rng.choice(ancs, size=max_anc, replace=False))

        for a in ancs:
            if a not in by_a:
                continue
            g = by_a[a]
            sub = g[g["cand"].isin(tmap)].copy()
            if len(sub) < 2:
                continue
            y = sub["cand"].map(tmap).values
            if y.sum() == 0 or y.sum() == len(y):
                continue
            sub["y"] = y
            sub["gid"] = gid
            sub["uid"] = uid
            parts.append(sub)
            gid += 1

    return pd.concat(parts, ignore_index=True)


def fit_attract_model(tr_df, va_df, seed=42):
    tr = tr_df.sort_values("gid")
    va = va_df.sort_values("gid")

    tr_p = Pool(tr[ATTR_COLS], tr["y"], group_id=tr["gid"])
    va_p = Pool(va[ATTR_COLS], va["y"], group_id=va["gid"])

    m = CatBoostRanker(
        loss_function="YetiRank",
        iterations=300,
        depth=6,
        learning_rate=0.06,
        random_seed=seed,
        thread_count=-1,
        verbose=100,
    )
    m.fit(tr_p, eval_set=va_p, use_best_model=True)
    return m
