import pandas as pd
from catboost import CatBoostRanker, Pool

RANK_COLS = [
    "max_att", "mean_att", "sum_att",
    "max_rel", "mean_rel",
    "cnt", "max_gcn", "max_txt",
    "c_pop", "c_ctr",
]


def collect_user_cands(splits, pairs_f, it2idx, stats_df, hist_parts=("hist",), top_m=100, sort_by="max_att"):
    by_a = {a: g for a, g in pairs_f.groupby("anchor")}
    lpop = stats_df["log_pop"].values
    ctr = stats_df["ctr"].values

    res = []
    for uid, d in splits.items():
        seen = set()
        liked = []
        for p in hist_parts:
            for k, v in d[p].items():
                if k in it2idx:
                    idx = it2idx[k]
                    seen.add(idx)
                    if v == 1:
                        liked.append(idx)

        tmp = [by_a[a] for a in liked if a in by_a]
        if not tmp:
            continue
        raw = pd.concat(tmp, ignore_index=True)
        raw = raw[~raw["cand"].isin(seen)]
        if len(raw) == 0:
            continue

        agg = raw.groupby("cand", as_index=False).agg(
            max_att=("p_att", "max"),
            mean_att=("p_att", "mean"),
            sum_att=("p_att", "sum"),
            max_rel=("p_rel", "max"),
            mean_rel=("p_rel", "mean"),
            cnt=("anchor", "count"),
            max_gcn=("cos_gcn", "max"),
            max_txt=("cos_txt", "max"),
        )
        agg["c_pop"] = lpop[agg["cand"].values]
        agg["c_ctr"] = ctr[agg["cand"].values]
        agg = agg.sort_values(sort_by, ascending=False).head(top_m)
        agg["uid"] = uid
        res.append(agg)

    return pd.concat(res, ignore_index=True)


def fit_ranker(cands_df, splits, it2idx, target_part="attr", seed=42):
    pos_by_u = {}
    for uid, d in splits.items():
        pos_by_u[uid] = {it2idx[k] for k, v in d[target_part].items() if v == 1 and k in it2idx}

    y = [1 if c in pos_by_u.get(u, ()) else 0 for u, c in zip(cands_df["uid"].values, cands_df["cand"].values)]
    df = cands_df.copy()
    df["y"] = y

    s = df.groupby("uid")["y"].sum()
    ok_u = set(s[s > 0].index)
    df = df[df["uid"].isin(ok_u)].sort_values("uid")

    u_all = df["uid"].unique()
    cut = int(len(u_all) * 0.85)
    tr = df[df["uid"].isin(set(u_all[:cut]))]
    va = df[df["uid"].isin(set(u_all[cut:]))]

    tr_p = Pool(tr[RANK_COLS], tr["y"], group_id=tr["uid"])
    va_p = Pool(va[RANK_COLS], va["y"], group_id=va["uid"])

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
