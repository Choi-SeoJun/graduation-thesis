"""Check tree explanations against a direct definition using all feature sets."""
import unittest
from itertools import combinations
from math import comb

from src.tree_attribution import tree_shap


class AttributionTest(unittest.TestCase):
    def test_constant_leaf(self):
        from sklearn.ensemble import ExtraTreesRegressor
        model = ExtraTreesRegressor(n_estimators=2, random_state=1).fit([[1], [2]], [3, 3])
        base, values = tree_shap(model, [[4]])
        self.assertEqual((base, values.item()), (3, 0))

    def test_repeated_splits_weighted_branches_and_unused_features(self):
        import numpy as np
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier

        rng = np.random.default_rng(215)
        x = rng.normal(size=(80, 4))
        x[:, 3] = 0
        y = x[:, 0] ** 2 + x[:, 1] - x[:, 2]
        for cls, outcome, output in [(ExtraTreesRegressor, y, 0),
                                     (RandomForestClassifier, y > 0, 1)]:
            model = cls(n_estimators=4, max_depth=4, random_state=23).fit(x, outcome)
            base, phi = tree_shap(model, x, output)
            pred = model.predict_proba(x)[:, 1] if output else model.predict(x)
            np.testing.assert_allclose(base + phi.sum(axis=1), pred, atol=1e-12)
            np.testing.assert_array_equal(phi[:, 3], 0)
            for row, actual in zip(x[:3], phi):
                def visit(tree, node, known):
                    f = tree.feature[node]
                    if f < 0:
                        return tree.value[node, 0, output]
                    left, right = tree.children_left[node], tree.children_right[node]
                    if f in known:
                        return visit(tree, left if np.float32(row[f]) <= tree.threshold[node] else right, known)
                    w = tree.weighted_n_node_samples
                    return sum(w[k] * visit(tree, k, known) for k in (left, right)) / w[node]

                def val(known):
                    return np.mean([visit(t.tree_, 0, known) for t in model.estimators_])

                self.assertAlmostEqual(base, val(set()))
                for f in range(4):
                    expected = sum((val(set(s) | {f}) - val(s)) / (4 * comb(3, n))
                                   for n in range(4) for s in combinations(set(range(4)) - {f}, n))
                    self.assertAlmostEqual(actual[f], expected, places=12)
