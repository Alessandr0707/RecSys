"""Кандидатогенерация: взвешенный item-граф, приближённый PPR и признаки."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import positives


def top_rows(matrix, limit):
    """Оставляем максимум limit положительных элементов на строку.
    Детерминированное разрешение равенства — по внутреннему ID.
    """
    matrix = matrix.tocsr()
    ptr, cols, vals = [0], [], []
    for a, b in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        ind, score = matrix.indices[a:b], matrix.data[a:b]
        good = score > 0
        ind, score = ind[good], score[good]
        if len(ind) > limit:
            # На границе отсечения сохраняем детерминированный меньший ID.
            cutoff = np.partition(score, -limit)[-limit]
            high = np.flatnonzero(score > cutoff)
            eq = np.flatnonzero(score == cutoff)
            select = np.r_[high, eq[np.argsort(ind[eq])[:limit-len(high)]]]
            ind, score = ind[select], score[select]
        cols.append(ind)
        vals.append(score)
        ptr.append(ptr[-1] + len(ind))
    return sparse.csr_matrix((np.concatenate(vals).astype(np.float32),
                              np.concatenate(cols).astype(np.int32),
                              np.asarray(ptr, dtype=np.int32)), shape=matrix.shape)


@dataclass
class Edges:
    src: np.ndarray
    dst: np.ndarray
    score: np.ndarray
    direct: np.ndarray
    position: np.ndarray
    ptr: np.ndarray
    n_items: int


def build_item_graph(history, degree=40, block=256):
    """W_ij = sum_u B_ui B_uj / max(1, |I_u^+|-1).
    Удаляем диагональ, оставляем degree соседей, L1-нормируем строки.
    Вычисление блоками, без плотной item × item матрицы.
    """
    B = positives(history)
    lengths = np.diff(B.indptr)
    user_weight = 1.0 / np.maximum(lengths - 1, 1)
    weighted = B.multiply(user_weight.astype(np.float32)[:, None]).tocsr()
    n = B.shape[1]
    blocks = []
    for start in range(0, n, block):
        end = min(start + block, n)
        cooc = (B[:, start:end].T @ weighted).tocsr()
        diag = np.arange(end-start)
        cooc[diag, np.arange(start, end)] = 0
        cooc.eliminate_zeros()
        blocks.append(top_rows(cooc, degree))
    graph = sparse.vstack(blocks, format="csr")
    return normalize(graph, norm="l1", axis=1, copy=False).astype(np.float32)


def personalized_pagerank(graph, limit=60, alpha=.85, steps=5, beam=120, block=256):
    """p^(t+1) = (1-alpha)e_i + alpha p^(t) P.
    На каждом шаге удерживаем beam наиболее весомых вершин (приближение,
    без перенормировки потерянной массы). После steps удаляем саму опору.
    """
    if beam < limit or not 0 < alpha < 1 or steps < 1:
        raise ValueError("Неверные параметры PPR")
    n = graph.shape[0]
    buffers = []
    for start in range(0, n, block):
        end = min(start+block, n)
        seed = sparse.csr_matrix((np.ones(end-start, dtype=np.float32),
                                (np.arange(end-start), np.arange(start, end))),
                                shape=(end-start, n))
        p = seed
        for _ in range(steps):
            p = top_rows((alpha * (p @ graph) + (1-alpha)*seed).tocsr(), beam)
        p[np.arange(end-start), np.arange(start,end)] = 0
        p.eliminate_zeros()
        buffers.append(top_rows(p, limit))
    result = sparse.vstack(buffers, format="csr")
    # Внутри списков сортируем по PPR.
    dst, scores, ranks = [], [], []
    for a, b in zip(result.indptr[:-1], result.indptr[1:]):
        j, s = result.indices[a:b], result.data[a:b]
        order = np.lexsort((j, -s))
        dst.append(j[order])
        scores.append(s[order])
        ranks.append(np.arange(1, len(j)+1, dtype=np.int16))
    src = np.repeat(np.arange(n, dtype=np.int32), np.diff(result.indptr))
    dst, scores = np.concatenate(dst), np.concatenate(scores)
    if not len(dst):
        raise ValueError("Граф не содержит i2i-кандидатов; увеличьте выборку или уменьшите MIN_LIKES")
    direct = np.asarray(graph[src, dst]).ravel().astype(np.float32)
    return Edges(src, dst, scores, direct, np.concatenate(ranks), result.indptr.copy(), n)


def pair_cosine(matrix, src, dst, batch=4096):
    out = np.empty(len(src), dtype=np.float32)
    for start in range(0, len(src), batch):
        sl = slice(start,start+batch)
        a, b = matrix[src[sl]], matrix[dst[sl]]
        out[sl] = (np.asarray(a.multiply(b).sum(axis=1)).ravel()
                   if sparse.issparse(matrix) else np.einsum("ij,ij->i", a, b))
    return out


def tfidf(documents, **kwargs):
    """Пустой словарь допустим (отсутствие содержательного текста)."""
    try:
        return TfidfVectorizer(dtype=np.float32, sublinear_tf=True, **kwargs).fit_transform(documents).tocsr()
    except ValueError as error:
        if "empty vocabulary" not in str(error) and "After pruning" not in str(error):
            raise
        return sparse.csr_matrix((len(documents), 1), dtype=np.float32)


def embed(matrix, dimensions, seed):
    k = min(dimensions, matrix.shape[0]-1, matrix.shape[1]-1)
    if matrix.nnz == 0:
        return np.zeros((matrix.shape[0],1),dtype=np.float32)
    if k < 2:
        return normalize(matrix.toarray().astype(np.float32))
    encoded = TruncatedSVD(n_components=k, n_iter=5, random_state=seed).fit_transform(matrix)
    return normalize(encoded.astype(np.float32))


def text_labels(edges, texts, seed, dim=64, lexical_strong=.12, lexical_min=.025, semantic_min=.60):
    """Слабая разметка по телу статьи: word-TF-IDF + LSA (локальный текстовый энкодер).
    Никакие body similarity не используются как признаки обучаемого классификатора.
    """
    x = tfidf(texts, analyzer="word", ngram_range=(1,1),
              min_df=2, max_features=30_000)
    lexical = pair_cosine(x, edges.src, edges.dst)
    semantic = pair_cosine(embed(x, dim, seed), edges.src, edges.dst)
    valid = np.diff(x.indptr) > 0
    labeled = valid[edges.src] & valid[edges.dst]
    related = (lexical >= lexical_strong) | ((lexical >= lexical_min) & (semantic >= semantic_min))
    return related, labeled, lexical, semantic


def pair_features(edges, history, titles, seed, latent_dim=48):
    """Признаки из H и метаданных: граф, SVD лайков, заголовки, популярность.
    SVD применяется к бинарной user×item матрице H.
    """
    liked = positives(history)
    likes = np.asarray(liked.sum(axis=0)).ravel()
    views = np.bincount(history.indices, minlength=history.shape[1]).astype(np.float32)
    prior = (likes.sum()+1)/(views.sum()+2)
    rate = (likes + 20*prior)/(views+20)
    latent = embed(liked.T.tocsr(), latent_dim, seed)
    title_word = tfidf(titles, ngram_range=(1,2), min_df=2, max_features=30_000)
    title_char = tfidf(titles, analyzer="char", ngram_range=(3,4), min_df=2, max_features=35_000)
    a,b = edges.src, edges.dst
    features = {
        "ppr": edges.score,
        "graph_direct": edges.direct,
        "ppr_inverse_rank": 1.0 / edges.position,
        "svd_cosine": pair_cosine(latent, a, b),
        "title_word_cosine": pair_cosine(title_word, a, b),
        "title_char_cosine": pair_cosine(title_char, a, b),
        "anchor_log_likes": np.log1p(likes[a]),
        "candidate_log_likes": np.log1p(likes[b]),
        "anchor_log_views": np.log1p(views[a]),
        "candidate_log_views": np.log1p(views[b]),
        "anchor_like_rate": rate[a],
        "candidate_like_rate": rate[b],
    }
    return np.column_stack(list(features.values())).astype(np.float32), list(features), likes, rate
