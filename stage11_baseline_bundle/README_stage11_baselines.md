# Stage11 additional algorithm baselines

This bundle contains supplementary implementations and result files for the Stage11 Revision 2 algorithm evaluation.

## Baselines

1. `chandran_peo.py`: direct Python implementation of the GenPEO Gray-code traversal and adjacent-transposition test described by Chandran, Ibarra, Ruskey, and Sawada (2003). The initial PEO is constructed by repeated simplicial-pair deletion. It does **not** implement the paper's optimized linear-time clique-tree initialization and is not the authors' original source code.
2. `benchmark_chandran_peo_vs_dp.py`: all-pairs support comparison between the Chandran-style streaming PEO generator and the instrumented exact DP. The support update exploits the fact that consecutive emitted PEOs differ by at most two adjacent transpositions.
3. `benchmark_chandran_random_ktree.py`: repeated random-growth k-tree comparison, five seeds per size-width pair for n=8,10,12 and widths 1,2,3 (45 instances). This is a separate random-growth sample and is not claimed to be uniform over labeled k-trees.
4. `benchmark_constraint_orientation_vs_dp.py`: small-instance brute-force orientation-constraint enumeration. For an isolated undirected chordal component, it enumerates all 2^|E| edge orientations and retains those that are acyclic and introduce no unshielded collider. This is **not** a SAT or BDD solver.
5. `test_chandran_exhaustive_n5.py`: exhaustive correctness test over all 822 chordal labeled graphs on five vertices, checking the PEO set against brute-force permutations and pair supports against the DP.

## Main validation counts

- All 822 chordal five-vertex graphs passed; 38,880 PEOs were generated; 8,220 pair comparisons matched the DP.
- Random-growth k-tree sample: 45 instances; DP completed 45; Chandran-style generator completed 44 and hit the two-million-PEO cap on one; 2,019 completed pair comparisons matched.
- Adversarial Chandran-style sample: complete/star/split/clique-chain families; complete K8, star n=8,10, split n=8,10, and clique-chain n=8,10,12,14,16,18,20 dual-completed comparisons all matched. Complete K10 and star/split n=12 reached the two-million-PEO cap; these are not counted as pairwise correctness checks.
- Brute-force orientation constraints: 17 instances; DP completed 17; constraint enumeration completed 16 and hit the five-million-assignment cap on one; all 486 completed pair comparisons matched.

## Interpretation cautions

- The Chandran-style timings are for this direct Python implementation, including repeated simplicial-pair initialization and incremental all-pairs support updates. They are not timings of the authors' original code or their optimized clique-tree initialization.
- Theoretical constant-amortized-time generation concerns PEO output generation; all-pairs support accumulation adds work.
- The orientation-constraint baseline is exhaustive enumeration of all edge orientations, not SAT/BDD.
- No memory comparison was measured for these two new baselines.
- The existing Stage11 speedup ratios of 922--1,229 are relative to the recursive simplicial-vertex PEO enumerator, not the Chandran-style implementation.

## Reference

L. S. Chandran, L. Ibarra, F. Ruskey, and J. Sawada. “Generating and characterizing the perfect elimination orderings of a chordal graph.” *Theoretical Computer Science*, 307(2):303–317, 2003. DOI: 10.1016/S0304-3975(03)00221-4.
