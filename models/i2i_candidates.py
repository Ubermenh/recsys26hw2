import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer


class LightGCN(nn.Module):
    def __init__(self, n_u, n_i, dim=32, n_layers=2):
        super().__init__()
        self.n_u = n_u
        self.n_i = n_i
        self.n_layers = n_layers
        self.u_emb = nn.Embedding(n_u, dim)
        self.i_emb = nn.Embedding(n_i, dim)
        nn.init.normal_(self.u_emb.weight, std=0.1)
        nn.init.normal_(self.i_emb.weight, std=0.1)

    def forward(self, adj):
        x = torch.cat([self.u_emb.weight, self.i_emb.weight], dim=0)
        outs = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            outs.append(x)
        x = torch.stack(outs, dim=0).mean(dim=0)
        return x[:self.n_u], x[self.n_u:]


def train_gcn(pos_u, pos_i, n_u, n_i, dim=32, epochs=10, bs=4096, lr=0.015, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cpu")

    r = np.concatenate([pos_u, pos_i + n_u])
    c = np.concatenate([pos_i + n_u, pos_u])
    adj = sp.coo_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n_u + n_i, n_u + n_i))
    deg = np.array(adj.sum(axis=1)).flatten()
    d_inv = np.power(np.maximum(deg, 1e-12), -0.5)
    vals = d_inv[adj.row] * adj.data * d_inv[adj.col]

    idx_t = torch.tensor(np.vstack([adj.row, adj.col]), dtype=torch.long, device=device)
    val_t = torch.tensor(vals, dtype=torch.float32, device=device)
    adj_t = torch.sparse_coo_tensor(idx_t, val_t, adj.shape, device=device).coalesce()

    model = LightGCN(n_u, n_i, dim=dim, n_layers=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    u_t = torch.tensor(pos_u, dtype=torch.long, device=device)
    i_t = torch.tensor(pos_i, dtype=torch.long, device=device)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(pos_u), device=device)
        for s in range(0, len(pos_u), bs):
            b = perm[s:s + bs]
            bu = u_t[b]
            bi = i_t[b]
            bneg = torch.randint(0, n_i, (len(bu),), device=device)

            ue, ie = model(adj_t)
            pos_sc = (ue[bu] * ie[bi]).sum(dim=1)
            neg_sc = (ue[bu] * ie[bneg]).sum(dim=1)
            loss = -torch.log(torch.sigmoid(pos_sc - neg_sc) + 1e-8).mean()
            reg = 1e-4 * (
                model.u_emb(bu).norm(2).pow(2)
                + model.i_emb(bi).norm(2).pow(2)
                + model.i_emb(bneg).norm(2).pow(2)
            ) / len(bu)

            opt.zero_grad()
            (loss + reg).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        _, ie = model(adj_t)
        res = ie.numpy()
    return normalize(res).astype(np.float32)


def make_embeddings(splits, meta, seed=42):
    items = meta["itemId"].tolist()
    it2idx = {x: i for i, x in enumerate(items)}
    uids = list(splits.keys())
    u2idx = {x: i for i, x in enumerate(uids)}

    pos_u = []
    pos_i = []
    shows = np.zeros(len(items), dtype=np.float32)
    likes = np.zeros(len(items), dtype=np.float32)

    for uid, d in splits.items():
        u = u2idx[uid]
        for iid, r in d["hist"].items():
            idx = it2idx[iid]
            shows[idx] += 1
            if r == 1:
                likes[idx] += 1
                pos_u.append(u)
                pos_i.append(idx)

    pos_u = np.array(pos_u, dtype=np.int64)
    pos_i = np.array(pos_i, dtype=np.int64)

    gcn = train_gcn(pos_u, pos_i, len(uids), len(items), seed=seed)

    mat = sp.csr_matrix((np.ones(len(pos_u), dtype=np.float32), (pos_u, pos_i)), shape=(len(uids), len(items)))
    svd = normalize(TruncatedSVD(n_components=32, random_state=seed).fit_transform(mat.T)).astype(np.float32)

    texts = (meta["title"] + " " + meta["content"].str.slice(0, 300)).tolist()
    tfidf = normalize(TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=2).fit_transform(texts))

    st = SentenceTransformer("cointegrated/rubert-tiny2", device="cpu")
    st.max_seq_length = 96
    txt = st.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True).astype(np.float32)
    del st

    stats_df = pd.DataFrame({
        "item_idx": np.arange(len(items)),
        "itemId": items,
        "shows": shows,
        "likes": likes,
        "log_pop": np.log1p(likes),
        "ctr": (likes + 1.0) / (shows + 10.0),
    })

    return {
        "items": items,
        "it2idx": it2idx,
        "gcn": gcn,
        "svd": svd,
        "tfidf": tfidf,
        "txt": txt,
        "stats_df": stats_df,
    }


def get_top_k(emb, k, bs=512):
    n = emb.shape[0]
    out = np.zeros((n, k), dtype=np.int32)
    emb_t = emb.T
    for s in range(0, n, bs):
        e = min(s + bs, n)
        sim = emb[s:e] @ emb_t
        for j in range(e - s):
            sim[j, s + j] = -1e9
        out[s:e] = np.argpartition(-sim, k, axis=1)[:, :k]
    return out


def build_pairs(embs, k_src=20, max_k=40):
    t_gcn = get_top_k(embs["gcn"], k_src)
    t_svd = get_top_k(embs["svd"], k_src)
    t_txt = get_top_k(embs["txt"], k_src)

    anc = []
    cnd = []
    for a in range(len(embs["items"])):
        seen = set()
        lst = []
        for x in list(t_gcn[a]) + list(t_svd[a]) + list(t_txt[a]):
            if x not in seen:
                seen.add(x)
                lst.append(x)
                if len(lst) == max_k:
                    break
        anc.extend([a] * len(lst))
        cnd.extend(lst)

    anc = np.array(anc, dtype=np.int32)
    cnd = np.array(cnd, dtype=np.int32)

    cos_gcn = (embs["gcn"][anc] * embs["gcn"][cnd]).sum(axis=1)
    cos_svd = (embs["svd"][anc] * embs["svd"][cnd]).sum(axis=1)
    cos_txt = (embs["txt"][anc] * embs["txt"][cnd]).sum(axis=1)
    cos_tfidf = np.asarray(embs["tfidf"][anc].multiply(embs["tfidf"][cnd]).sum(axis=1)).ravel()

    lpop = embs["stats_df"]["log_pop"].values
    ctr = embs["stats_df"]["ctr"].values

    df = pd.DataFrame({
        "anchor": anc,
        "cand": cnd,
        "cos_gcn": cos_gcn,
        "cos_svd": cos_svd,
        "cos_txt": cos_txt,
        "cos_tfidf": cos_tfidf,
        "a_pop": lpop[anc],
        "c_pop": lpop[cnd],
        "c_ctr": ctr[cnd],
        "pop_rat": (lpop[cnd] + 0.1) / (lpop[anc] + 0.1),
    })
    return df
