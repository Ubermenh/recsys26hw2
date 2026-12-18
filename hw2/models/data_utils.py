import ast
import csv
import gzip
import os
import sys
import numpy as np
import pandas as pd

csv.field_size_limit(sys.maxsize)


def load_data(data_dir, n_users=4000, min_pos=20, min_cnt=5, seed=42):
    rng = np.random.default_rng(seed)

    meta = pd.read_csv(
        os.path.join(data_dir, "item_meta.gz"),
        compression="gzip",
        index_col=0,
        dtype={"itemId": str},
    )
    meta["title"] = meta["title"].fillna("").astype(str)
    meta["content"] = meta["content"].fillna("").astype(str)
    meta_ids = set(meta["itemId"])

    raw_u = 0
    raw_tr_n = 0
    raw_te_n = 0
    good_users = []

    with gzip.open(os.path.join(data_dir, "user_ratings.gz"), "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_u += 1
            tr = ast.literal_eval(row["trainRatings"])
            te = ast.literal_eval(row["testRatings"])
            raw_tr_n += len(tr)
            raw_te_n += len(te)

            tr_pos = sum(1 for k, v in tr.items() if v == 1 and k in meta_ids)
            te_pos = sum(1 for k, v in te.items() if v == 1 and k in meta_ids)
            if tr_pos >= min_pos and te_pos >= 1:
                good_users.append((str(row["userId"]), tr, te))

    if len(good_users) > n_users:
        idxs = sorted(rng.choice(len(good_users), size=n_users, replace=False))
        good_users = [good_users[i] for i in idxs]

    cnts = {}
    for _, tr, _ in good_users:
        for iid in tr:
            if iid in meta_ids:
                cnts[iid] = cnts.get(iid, 0) + 1

    catalog = {k for k, v in cnts.items() if v >= min_cnt}

    users = {}
    drop_u = 0
    drop_test_pos = 0
    keep_test_pos = 0
    keep_tr = 0

    for uid, tr, te in good_users:
        tr2 = {k: int(v) for k, v in tr.items() if k in catalog}
        all_te_pos = sum(1 for v in te.values() if v == 1)
        te2 = {k: int(v) for k, v in te.items() if k in catalog}
        te_pos = sum(1 for v in te2.values() if v == 1)

        if sum(tr2.values()) < 5 or te_pos == 0:
            drop_u += 1
            drop_test_pos += all_te_pos
            continue

        drop_test_pos += all_te_pos - te_pos
        keep_test_pos += te_pos
        keep_tr += len(tr2)
        users[uid] = {"train": tr2, "test": te2}

    meta = meta[meta["itemId"].isin(catalog)].drop_duplicates("itemId").reset_index(drop=True)

    stats = {
        "raw_users": raw_u,
        "raw_items": len(meta_ids),
        "raw_train_inter": raw_tr_n,
        "raw_test_inter": raw_te_n,
        "filtered_users": len(users),
        "filtered_items": len(meta),
        "filtered_train_inter": keep_tr,
        "excluded_users": drop_u,
        "excluded_test_pos": drop_test_pos,
        "kept_test_pos": keep_test_pos,
    }
    return users, meta, stats


def make_splits(users, seed=42):
    rng = np.random.default_rng(seed)
    res = {}
    for uid, d in users.items():
        arr = list(d["train"].items())
        rng.shuffle(arr)
        n = len(arr)
        c1 = max(1, int(n * 0.6))
        c2 = max(c1 + 1, int(n * 0.85))
        res[uid] = {
            "hist": dict(arr[:c1]),
            "attr": dict(arr[c1:c2]),
            "val": dict(arr[c2:]),
            "test": d["test"],
        }
    return res
