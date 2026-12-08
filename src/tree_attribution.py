"""Exact path-dependent Shapley values for the study's shallow sklearn forests.

For a single leaf, feature j contributes a path probability p_j if unknown
(product of child/parent training weights) or its path indicator I_j if known.
Its value function is the leaf value times the product of p_j + (I_j-p_j) z_j,
where z_j is membership in the coalition. In the expansion each nonconstant
monomial's coefficient is shared equally among its members. Repeated splits
on a feature must be combined *before* expanding. Complexity is exponential
only in the number of distinct features on one path (at most four here).
"""
from itertools import combinations


def tree_shap(model, X, output=0):
    """Return (mean root value, observations × features) in the forest's output units."""
    import numpy as np

    x = np.asarray(X, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != model.n_features_in_ or not np.isfinite(x).all():
        raise ValueError("Expected a finite 2-D matrix of fitted width")
    phi = np.zeros(x.shape)
    base = 0.
    count = len(model.estimators_)

    def visit(node, path):
        f = tree.feature[node]
        if f < 0:
            leaf = tree.value[node, 0, output] / count
            keys = tuple(path)
            for size in range(1, len(keys) + 1):
                for members in combinations(keys, size):
                    term = leaf / size
                    for key, (p, flag) in path.items():
                        term = term * (flag - p if key in members else p)
                    for key in members:
                        phi[:, key] += term
            return
        go_left = x[:, f] <= tree.threshold[node]
        p, flag = path.get(f, (1., True))
        for child, match in ((tree.children_left[node], go_left), (tree.children_right[node], ~go_left)):
            step = tree.weighted_n_node_samples[child] / tree.weighted_n_node_samples[node]
            visit(child, {**path, f: (p * step, flag & match)})

    for estimator in model.estimators_:
        tree = estimator.tree_
        base += tree.value[0, 0, output] / count
        visit(0, {})
    return base, phi
