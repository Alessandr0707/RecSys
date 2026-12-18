"""Единая оценочная когорта и метрики с полным множеством допустимых целей."""
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from .ranking import history_row, unseen_mask
from .learning import matched_groups


def eligible(known, heldout, catalog, unseen_positive=None):
    """known и heldout заданы в глобальном пространстве ID.
    Возвращаем цели в локальном каталоге. Известные оценки и цели вне каталога
    отбрасываются последовательно; отсутствие цели или опоры исключает пользователя.
    Пропущенные генератором допустимые цели не исключаются.
    """
    local = np.full(len(catalog),-1,dtype=np.int32)
    local[catalog] = np.arange(catalog.sum(),dtype=np.int32)
    outside = int(np.sum(unseen_positive)) if unseen_positive is not None else 0
    goals_total = outside
    already = absent_anchor = 0
    no_targets = no_anchor = 0
    valid = np.zeros(known.shape[0],dtype=bool)
    targets = []
    for u in range(known.shape[0]):
        seen, values = history_row(known,u)
        if issparse(heldout):
            ids, y = history_row(heldout,u)
            goal = ids[y>0]
        else:
            goal = np.fromiter((i for i,v in heldout[u].items() if v==1), dtype=np.int32)
        goals_total += len(goal)
        inside = goal[catalog[goal]]
        outside += len(goal)-len(inside)
        novel = inside[unseen_mask(inside,seen)]
        already += len(inside)-len(novel)
        anchor = bool(np.any(catalog[seen] & (values>0)))
        if not len(novel):
            no_targets += 1
        elif not anchor:
            no_anchor += 1
            absent_anchor += len(novel)
        else:
            valid[u] = True
        targets.append(np.sort(local[novel]))
    remaining = sum(len(t) for t,v in zip(targets,valid) if v)
    assert goals_total == outside+already+absent_anchor+remaining
    stats = {"Пользователи всего":len(valid), "Без допустимых целей":no_targets,
             "С целью, без опоры":no_anchor, "Оценены":int(valid.sum()),
             "Исключено пользователей":int((~valid).sum()),"Цели (1) всего":goals_total,
             "Цели вне каталога":outside,"Цели уже известны":already,
             "Цели пользователей без опоры":absent_anchor,
             "Допустимые цели":remaining,"Исключено целей":goals_total-remaining}
    return valid, targets, stats


def dcg(relevance, K):
    y = np.asarray(relevance,dtype=float)[:K]
    return float(np.sum(y/np.log2(np.arange(len(y))+2)))


def metrics_at(recs, targets, valid, K=10):
    recall, ndcg = [],[]
    for i in np.flatnonzero(valid):
        target = targets[i]
        hits = np.isin(recs[i][:K],target)
        recall.append(hits.sum()/len(target))
        ndcg.append(dcg(hits,K)/dcg(np.ones(min(K,len(target))),K))
    return {"Recall":float(np.mean(recall)) if recall else np.nan,
            "NDCG":float(np.mean(ndcg)) if ndcg else np.nan,
            "Пользователи":len(recall)}


def final_table(predictions, targets, valid, K=10):
    rows = []
    for name,recs in predictions.items():
        m = metrics_at(recs,targets,valid,K)
        rows.append({"Метод":name, f"Recall@{K}":m["Recall"],f"NDCG@{K}":m["NDCG"],
                     "Пользователи":m["Пользователи"],
                     "Средняя длина":np.mean([len(recs[u]) for u in np.flatnonzero(valid)]) if valid.any() else np.nan})
    return pd.DataFrame(rows).set_index("Метод")


def recall_candidates(raw, filtered, targets, valid, M):
    return pd.DataFrame([{
        "Вариант":name, f"Recall@{M}": metrics_at(rec,targets,valid,M)["Recall"],
        "Среднее число кандидатов":np.mean([len(rec[i]) for i in np.flatnonzero(valid)]) if valid.any() else np.nan,
    } for name,rec in [("До фильтра",raw),("После фильтра",filtered)]]).set_index("Вариант")


def attraction_eval(edges, grid, known, heldout, valid, targets, rel, attr, K=10):
    """Сравнение на идентичном наборе наблюдаемых пар после фильтра.
    NDCG усредняется по (пользователь, опорный объект), с отчётом охвата.
    """
    # [число групп, сумма NDCG rel, сумма NDCG attr, число оценок]
    totals = {"Есть положительная оценка":np.zeros(4),"Есть 0 и 1":np.zeros(4)}
    users = {k:set() for k in totals}
    goals = {k:set() for k in totals}
    goal_sets = [set(t.tolist()) for t in targets]
    zero_groups = 0
    for u,anchor,e,y in matched_groups(edges,grid,known,heldout):
        if not valid[u]:
            continue
        if not y.any():
            zero_groups += 1
            continue
        ideal = dcg(np.ones(min(K,int(y.sum()))),K)
        scores = []
        for score in (rel,attr):
            order = np.lexsort((edges.dst[e],-score[e]))
            scores.append(dcg(y[order],K)/ideal)
        categories = ["Есть положительная оценка"]
        if (~y).any():
            categories.append("Есть 0 и 1")
        for category in categories:
            totals[category] += [1,*scores,len(y)]
            users[category].add(u)
            goals[category].update((u,int(i)) for i in edges.dst[e[y]] if int(i) in goal_sets[u])
    total_goals = sum(len(t) for t,v in zip(targets,valid) if v)
    rows = []
    for name,(n,r,a,count) in totals.items():
        rows.append({"Группы":name,"Число групп":int(n),"Оценок":int(count),
                     f"NDCG@{K} по релевантности":r/n if n else np.nan,
                     f"NDCG@{K} по аттрактивности":a/n if n else np.nan,
                     "Пользователи в группах":len(users[name]),
                     "Пользователи вне групп":int(valid.sum())-len(users[name]),
                     "Уникальные цели в группах":len(goals[name]),
                     "Цели вне групп":total_goals-len(goals[name])})
    return pd.DataFrame(rows).set_index("Группы"), zero_groups
