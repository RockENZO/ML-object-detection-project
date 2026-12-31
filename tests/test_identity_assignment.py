"""Check the aggregate IDTP objective, independent of tie-breaking."""
from collections import Counter
import random
import unittest

from match_analysis.evaluation import identity_matches
from tools.benchmark_identity import dense


class IdentityAssignmentTests(unittest.TestCase):
    def test_empty_and_single(self):
        self.assertEqual(identity_matches(Counter()), 0)
        self.assertEqual(identity_matches(Counter({("p", "t"): 7})), 7)

    def test_one_heavy_edge_can_outweigh_two_light_edges(self):
        # Forcing maximum cardinality before maximizing weight gives 2.
        pairs = Counter({("a", "x"): 9, ("a", "y"): 1, ("b", "x"): 1})
        self.assertEqual(identity_matches(pairs), 9)

    def test_no_full_real_assignment_and_unbalanced_sides(self):
        pairs = Counter({("a", 1): 3, ("b", 1): 4, ("c", 2): 7,
                         ("c", 3): 5, ("c", 4): 5})
        self.assertEqual(identity_matches(pairs), 11)
        self.assertEqual(identity_matches(Counter({(b, a): n for (a, b), n in pairs.items()})), 11)

    def test_seeded_dense_parity(self):
        rng = random.Random(1231)
        for _ in range(300):
            n, m = rng.randint(1, 20), rng.randint(1, 20)
            density = rng.choice([0.02, 0.15, 0.5, 1.0])
            pairs = Counter({(i, j): rng.randint(1, 9)
                             for i in range(n) for j in range(m) if rng.random() < density})
            self.assertEqual(identity_matches(pairs), dense(pairs))

    def test_many_disjoint_tracks(self):
        pairs = Counter({(i, str(i)): 2 for i in range(10000)})
        self.assertEqual(identity_matches(pairs), 20000)
