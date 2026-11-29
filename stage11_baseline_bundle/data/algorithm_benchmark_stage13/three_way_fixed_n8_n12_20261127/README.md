# Three-way all-pairs support benchmark

Compares production target-pair DP, recursive simplicial-vertex PEO enumeration, and the direct Python Chandran/GenPEO CAT-style generator on identical fixed chordal graphs.

All methods compute support for every unordered vertex pair. DP runs once per pair; the two enumerators share each PEO traversal across all pairs. Completed support sets are compared exactly against DP. Capped and timed-out runs are censored and excluded from speedup calculations.

The Chandran implementation is the project's direct Python GenPEO/adjacent-transposition implementation, not the original authors' optimized code and not a claim of their full linear-time clique-tree initialization. Its initialization, generator-next, and support-update times are reported separately.

Memory fields are tracemalloc Python-allocation peaks on representative clique-chain instances only; they are not total process RSS.
