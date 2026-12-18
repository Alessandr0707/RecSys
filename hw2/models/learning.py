"""Обучение релевантности и аттрактивности на строго отдельных наблюдениях."""
import warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score


class ConstantModel:
    def __init__(self, value):
        self.value = float(value)

    def predict_proba(self, X):
        p = np.full(len(X), self.value, dtype=np.float32)
        return np.column_stack((1-p, p))


def booster(X, y, seed, iterations=85, balanced=False):
    if not len(y):
        warnings.warn("Нет обучающих наблюдений: используется константа 0.5.")
        return ConstantModel(.5)
    if len(np.unique(y)) < 2:
        warnings.warn("В обучающей выборке только один класс: используется константа.")
        return ConstantModel((np.sum(y)+1)/(len(y)+2))
    model = HistGradientBoostingClassifier(max_iter=iterations, learning_rate=.10,
                max_leaf_nodes=23, min_samples_leaf=max(5, min(40, len(y)//100)),
                l2_regularization=2.0, early_stopping=False, random_state=seed,
                class_weight="balanced" if balanced else None)
    return model.fit(X, y.astype(np.int8))


def predict_batches(model, X, batch=65_536):
    out = np.empty(len(X), dtype=np.float32)
    for lo in range(0,len(X),batch):
        out[lo:lo+batch] = model.predict_proba(X[lo:lo+batch])[:,1]
    return out


def relevance_oof(edges, X, y, labeled, seed, folds=3, sample=180_000):
    """OOF-прогнозы. Обе ориентации неупорядоченной пары в одном фолде."""
    key = np.minimum(edges.src,edges.dst).astype(np.int64)*edges.n_items + np.maximum(edges.src,edges.dst)
    fold = ((key*104729+seed) % 1_000_003) % folds
    rng = np.random.default_rng(seed)
    pred = np.empty(len(X), dtype=np.float32)
    for k in range(folds):
        valid_idx = np.flatnonzero(fold == k)
        train_idx = np.flatnonzero((fold != k) & labeled)
        if len(train_idx) > sample:
            train_idx = rng.choice(train_idx, sample, replace=False)
        model = booster(X[train_idx], y[train_idx], seed+k, balanced=True)
        for i in range(0,len(valid_idx),65_536):
            ids = valid_idx[i:i+65_536]
            pred[ids] = model.predict_proba(X[ids])[:,1]
    return pred


def edge_grid(edges, keep=None):
    """Таблица edge_id на позициях i2i; -1 означает отсутствие ребра."""
    length = np.diff(edges.ptr)
    if keep is None:
        keep = np.ones(len(edges.dst), dtype=bool)
    # Используем исходные позиции и маску; пустые места не сдвигают индексы.
    grid = np.full((edges.n_items, int(length.max())), -1, dtype=np.int32)
    ids = np.flatnonzero(keep)
    grid[edges.src[ids], edges.position[ids]-1] = ids
    return grid


def matched_groups(edges, grid, known, heldout):
    """Для положительных опор из known ищем только ЯВНО оценённых кандидатов
    в heldout. Возвращаем (user, anchor, edge_ids, binary labels).
    """
    for u in range(known.shape[0]):
        a,b = known.indptr[u:u+2]
        anchors = known.indices[a:b][known.data[a:b] > 0]
        l,r = heldout.indptr[u:u+2]
        items, vals = heldout.indices[l:r], heldout.data[l:r]
        if not len(anchors) or not len(items):
            continue
        table = grid[anchors]
        good = table >= 0
        aids, positions = np.where(good)
        e = table[aids, positions]
        if not len(e):
            continue
        p = np.searchsorted(items, edges.dst[e])
        found = (p < len(items)) & (items[np.minimum(p, len(items)-1)] == edges.dst[e])
        e, group, y = e[found], aids[found], vals[p[found]] > 0
        if not len(e):
            continue
        bounds = np.r_[0, np.flatnonzero(np.diff(group))+1, len(group)]
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            yield u, int(anchors[group[lo]]), e[lo:hi], y[lo:hi]


def fit_attraction(edges, grid, X, relevance, history, labels, seed, sample=350_000):
    """Каждое наблюдение — (u, liked anchor, rated candidate), метка 0/1.
    Дубли одной пары от разных пользователей — разные явные наблюдения.
    """
    edge_parts, ys = [], []
    for _,_,e,y in matched_groups(edges, grid, history, labels):
        edge_parts.append(e)
        ys.append(y)
    e = np.concatenate(edge_parts) if edge_parts else np.empty(0, dtype=np.int32)
    y = np.concatenate(ys) if ys else np.empty(0, dtype=bool)
    counts = (int((~y).sum()), int(y.sum()))
    if len(y) > sample:
        idx = np.random.default_rng(seed).choice(len(y), sample, replace=False)
        e, y = e[idx], y[idx]
    features = np.column_stack((X[e], relevance[e]))
    model = booster(features, y, seed+31)
    result = np.full(len(X), np.nan, dtype=np.float32)
    retained = grid[grid>=0]
    for lo in range(0,len(retained),65_536):
        idx = retained[lo:lo+65_536]
        result[idx] = model.predict_proba(np.column_stack((X[idx],relevance[idx])))[:,1]
    return result, counts


def pair_metrics(y, labeled, scores, keep, edges):
    selected = labeled & keep
    base = float(y[labeled].mean()) if labeled.any() else np.nan
    filtered = float(y[selected].mean()) if selected.any() else np.nan
    result = dict(related_before=base, related_after=filtered,
                  length_before=len(keep)/edges.n_items,
                  length_after=keep.sum()/edges.n_items,
                  labeled_before=int(labeled.sum()), labeled_after=int(selected.sum()),
                  pairs_before=len(keep), pairs_after=int(keep.sum()),
                  labeled_positives_removed=int((y & labeled & ~keep).sum()))
    if len(np.unique(y[labeled])) == 2:
        result.update(roc_auc=roc_auc_score(y[labeled],scores[labeled]),
                      average_precision=average_precision_score(y[labeled],scores[labeled]))
    return result
