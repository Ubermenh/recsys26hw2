import numpy as np


def dcg(rels, k=10):
    rels = np.asarray(rels[:k], dtype=np.float64)
    if len(rels) == 0:
        return 0.0
    return float(np.sum(rels / np.log2(np.arange(2, len(rels) + 2))))


def ndcg_k(preds, pos_set, k=10):
    if not pos_set:
        return np.nan
    rels = [1.0 if x in pos_set else 0.0 for x in preds[:k]]
    idcg = dcg(np.ones(min(k, len(pos_set))), k=k)
    return dcg(rels, k=k) / idcg if idcg > 0 else 0.0


def recall_k(preds, pos_set, k=10):
    if not pos_set:
        return np.nan
    hit = sum(1 for x in preds[:k] if x in pos_set)
    return hit / len(pos_set)


def group_ndcg10(df, col):
    vals = []
    for _, g in df.groupby("gid"):
        g = g.sort_values(col, ascending=False)
        pos = set(g.loc[g["y"] == 1, "cand"])
        vals.append(ndcg_k(g["cand"].tolist(), pos, k=10))
    return float(np.nanmean(vals))


def eval_recs(recs, splits, it2idx, k=10):
    ndcgs = []
    recalls = []
    for uid, d in splits.items():
        pos = {it2idx[iid] for iid, r in d["test"].items() if r == 1 and iid in it2idx}
        if not pos:
            continue
        p = recs.get(uid, [])
        ndcgs.append(ndcg_k(p, pos, k=k))
        recalls.append(recall_k(p, pos, k=k))
    return {"NDCG@10": float(np.mean(ndcgs)), "Recall@10": float(np.mean(recalls))}
