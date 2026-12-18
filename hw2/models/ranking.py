"""Агрегация i2i, персональный бустинг и сборка top-K."""
import numpy as np
from .learning import booster


def history_row(matrix, u):
    a,b = matrix.indptr[u:u+2]
    return matrix.indices[a:b], matrix.data[a:b]


def unseen_mask(items, seen):
    if not len(seen):
        return np.ones(len(items), dtype=bool)
    p = np.searchsorted(seen, items)
    return (p == len(seen)) | (seen[np.minimum(p,len(seen)-1)] != items)


def collect(edges, grid, u_items, u_values, M, rel, attr, likes, rates):
    """Суммируем PPR от всех лайкнутых опор, отсекаем виденные статьи,
    дедуплицируем. Один и тот же лимит M во всех персональных вариантах.
    """
    anchors = u_items[u_values > 0]
    e = grid[anchors].ravel()
    e = e[e >= 0]
    if not len(e):
        return np.empty(0, dtype=np.int32), np.empty((0,12),dtype=np.float32)
    e = e[unseen_mask(edges.dst[e], u_items)]
    if not len(e):
        return np.empty(0, dtype=np.int32), np.empty((0,12),dtype=np.float32)
    items, inverse = np.unique(edges.dst[e], return_inverse=True)
    n = len(items)
    support = np.bincount(inverse, minlength=n)
    ppr = np.bincount(inverse, weights=edges.score[e], minlength=n)
    rel_max = np.zeros(n, dtype=np.float32)
    attr_max = np.zeros(n, dtype=np.float32)
    rel_mean = np.bincount(inverse, weights=rel[e], minlength=n)/support
    attr_e = np.nan_to_num(attr[e], nan=0.0)
    attr_mean = np.bincount(inverse, weights=attr_e, minlength=n)/support
    np.maximum.at(rel_max, inverse, rel[e])
    np.maximum.at(attr_max, inverse, attr_e)
    rr = np.bincount(inverse, weights=1.0/(10+edges.position[e]), minlength=n)
    order = np.lexsort((items, -ppr))[:M]
    features = np.column_stack((ppr, support, rel_max, rel_mean, attr_max, attr_mean,
                                rr, np.log1p(likes[items]), rates[items],
                                np.full(n,np.log1p(len(u_items))),
                                np.full(n,np.log1p(len(anchors))),
                                np.full(n,len(anchors)/max(len(u_items),1))))
    return items[order], features[order].astype(np.float32)


def fit_personal_ranker(edges, grid, known, heldout, rel, attr, likes, rates, M, seed):
    Xs, ys = [], []
    for u in range(known.shape[0]):
        ui, uv = history_row(known,u)
        ids, X = collect(edges,grid,ui,uv,M,rel,attr,likes,rates)
        targets, values = history_row(heldout, u)
        if not len(ids) or not len(targets):
            continue
        pos = np.searchsorted(targets,ids)
        match = (pos < len(targets)) & (targets[np.minimum(pos,len(targets)-1)] == ids)
        if match.any():
            Xs.append(X[match])
            ys.append(values[pos[match]] > 0)
    X = np.concatenate(Xs) if Xs else np.empty((0,12),dtype=np.float32)
    y = np.concatenate(ys) if ys else np.empty(0,dtype=bool)
    model = booster(X,y,seed+59,iterations=100)
    return model, (int((~y).sum()),int(y.sum()))


def rank_by(ids, scores, secondary, K):
    order = np.lexsort((ids,-secondary,-scores))[:K]
    return ids[order]


def popularity_supplement(ranked, pop, seen, K):
    """Одинаковый fallback для всех вариантов, только в конец списка.
    Не используем тестовую информацию, не добавляем прочитанные статьи.
    """
    ranked = np.asarray(ranked,dtype=np.int32)
    if len(ranked) >= K:
        return ranked[:K]
    forbidden = set(seen.tolist()) | set(ranked.tolist())
    remaining = []
    for item in pop:
        if int(item) not in forbidden:
            remaining.append(item)
            if len(remaining) == K-len(ranked):
                break
    return np.r_[ranked,np.asarray(remaining,dtype=np.int32)]


def candidates_and_predictions(edges, raw_grid, filtered_grid, known, rel, attr,
                               likes, rates, model, M=100, K=10, recommend=True):
    pop = np.lexsort((np.arange(len(likes)), -likes))
    names = ["Популярность", "Релевантность до фильтра", "Релевантность", "Аттрактивность", "Персональный бустинг"]
    outputs = {name: [] for name in names}
    raw_candidates, filtered_candidates = [], []
    supplement_count = 0
    # Предсказываем бустинг одним батчем, а не 10 тыс. отдельных вызовов sklearn.
    batch_ids, batch_X, batch_seen = [], [], []
    for u in range(known.shape[0]):
        ui,uv = history_row(known,u)
        raw,raw_X = collect(edges,raw_grid,ui,uv,M,rel,attr,likes,rates)
        ids,X = collect(edges,filtered_grid,ui,uv,M,rel,attr,likes,rates)
        raw_candidates.append(raw)
        filtered_candidates.append(ids)
        if recommend:
            raw_top = popularity_supplement(rank_by(raw,raw_X[:,2],raw_X[:,0],K),pop,ui,K)
            assert len(raw_top)==len(np.unique(raw_top)) and unseen_mask(raw_top,ui).all()
            outputs[names[1]].append(raw_top)
            batch_ids.append(ids)
            batch_X.append(X)
            batch_seen.append(ui)
    if recommend:
        lengths = np.array([len(x) for x in batch_ids])
        bounds = np.r_[0,lengths.cumsum()]
        Xall = np.concatenate(batch_X) if batch_X else np.empty((0,12))
        if len(Xall):
            from .learning import predict_batches
            final = predict_batches(model,Xall)
        else:
            final = np.empty(0)
        for u,(ids,X,seen) in enumerate(zip(batch_ids,batch_X,batch_seen)):
            rel_top = rank_by(ids,X[:,2],X[:,0],K)
            attr_top = rank_by(ids,X[:,4],X[:,0],K)
            final_top = rank_by(ids,final[bounds[u]:bounds[u+1]],X[:,0],K)
            supplement_count += len(final_top)<K
            for name,ranked in zip([names[0],*names[2:]],([],rel_top,attr_top,final_top)):
                rec = popularity_supplement(ranked,pop,seen,K)
                assert len(rec)==len(np.unique(rec)) and unseen_mask(rec,seen).all()
                assert len(rec) == min(K,len(pop)-len(seen))
                outputs[name].append(rec)
    return raw_candidates, filtered_candidates, outputs, supplement_count
