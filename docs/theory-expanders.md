# Why tabular foundation models fit: universal approximation, sparse networks and expanders

A theory note. The question: can we explain *why* a prior-fitted network such as TabPFN works on real tabular data,
by arguing that

1. any real data distribution is (approximately) a structural model with neural-network edges,
2. those networks can be replaced by sparse, bounded-width ones,
3. sparse random networks are what the prior samples, so real data looks "prior-typical",
4. and therefore the single forward pass converges quickly towards the Bayes floor?

Status labels used throughout: **proved** (a proof is given here or in a checked source), **cited** (statement
checked against the source text this session), **cited, abstract only**, **from memory** (not checked this session),
**measured** (computed here), **conjecture**.

Summary of the outcome, up front:
- Steps 1, 3 (in part) and 4 (as a conditional statement) are covered by existing results.
- For step 2, a simple lemma is proved below (Lemma 1): *any* expander mask sparsifies a low-rank, incoherent weight
  matrix, with an error that depends on the degree but not on the width. Because the mask can be any expander, and
  random masks are expanders with high probability, a prior pays nothing to "choose" the mask.
- **But** the lemma's own numbers show its limits: for exactly low-rank layers a narrow (factorised) layer is cheaper
  than an expander mask, and for noise-like full-rank layers sparsification fails (measured). So expanders are not the
  missing link for TabPFN in general. They matter only for wide layers whose weights are spectrally dominated but not
  exactly low-rank.
- Section 9 states what the steering loop certifies: it is Box's loop, and "indistinguishable" means a small integral
  probability metric over the recorded tests at a given sample size — never absolute coverage.

---

## 1. Setup

- Data: a joint distribution P\* on tabular rows x = (x_1, …, x_p), mixed numeric/categorical, possibly with point
  masses (e.g. our `sarah` column: 87% zeros) and missing values.
- A **structural model with network edges**: a DAG over nodes, and x_i = f_i(x_parents(i), U_i) with independent
  noise U_i and each f_i a ReLU (or other) MLP.
- A **prior-fitted network (PFN)**: a transformer trained on datasets sampled from a prior Π over such models, so
  that its output approximates the posterior predictive distribution (PPD) under Π (Müller et al. 2022, from memory;
  the statistical reading is in Nagler 2023, cited, abstract only).

---

## 2. The chain, step by step

### T1 — Representation: every joint distribution is a structural model on a complete DAG. **Proved (standard).**

Chain rule: p(x) = ∏_i p(x_i | x_<i) for any order. Noise outsourcing: for each conditional there is a measurable
f_i with x_i = f_i(x_<i, U_i), U_i ~ Uniform[0,1] independent of x_<i (Kallenberg 2002, Lemma 3.22, as cited by
later work; the neural-network use is Bloem-Reddy & Teh 2020 — cited, secondary source). This holds for any
distribution on standard Borel spaces, including point masses and categorical values.

### T2 — Dense approximation by MLPs. **Proved (standard), with one constraint on width.**

Each f_i can be approximated by an MLP (Leshno et al. 1993 for non-polynomial activations — from memory; rates for
smooth classes in Yarotsky 2017 — from memory). For bounded width: ReLU networks are universal in L^p iff
width ≥ max{d_x + 1, d_y} (Park, Yun, Lee & Shin, ICLR 2021 — **cited, abstract only**; earlier bounds d_x+1 to d_x+4
in Lu et al. 2017). At that width, depth must grow as the error shrinks.

For our data a node at step t has about 51 inputs (4 lags × 10 columns, the columns already drawn at step t, step
index, group length), so width ≥ 52 suffices for universality. Bounded width is therefore cheap here; it constrains
in-degree, not practicality.

### T3 — Sparsification by expander masks. **Proved below for low-rank incoherent layers (Lemma 1); open in general.**

See Section 3.

### T4 — Random masks are expanders. **Cited (two results).**

- Random d-regular graphs have second eigenvalue ≤ 2√(d−1) + ε with probability → 1 (Friedman, *A proof of Alon's
  second eigenvalue conjecture*, Memoirs AMS 195, 2008 — cited, abstract only; shorter proof by Bordenave 2015).
- Bipartite Ramanujan graphs (λ ≤ 2√(d−1)) exist for every degree d ≥ 3, and (c,d)-biregular ones with
  λ ≤ √(c−1) + √(d−1) (Marcus, Spielman & Srivastava, Annals of Math. 182, 2015 — cited, abstract only).
- Measured here (Section 4): sums of d random permutation matrices on n = 512 have λ within 1% of 2√(d−1).
- TabPFN's prior uses Bernoulli edge-dropout, not regular masks (Section 5). For Bernoulli bipartite graphs with
  expected degree d ≳ log n the second eigenvalue is O(√d) with high probability (Feige & Ofek 2005 — from memory).

### T5 — Posterior contraction rate from prior mass. **Cited (conditional statements).**

- Rate theorem: the posterior contracts at rate ε_n when the prior puts mass ≳ exp(−c·n·ε_n²) on KL-neighbourhoods of
  P\* and an entropy condition holds (Ghosal, Ghosh & van der Vaart, Ann. Statist. 28(2), 2000 — cited, abstract only).
- Misspecified prior: the posterior concentrates near the KL-closest point of the prior's support (Kleijn & van der
  Vaart, arXiv math/0607023 — cited, abstract only).
- For **sparse deep ReLU networks** this is already done: spike-and-slab priors give near-minimax contraction
  n^(−α/(2α+p))·log^δ(n) for α-Hölder functions (Polson & Ročková, NeurIPS 2018 — cited, abstract only), the
  Bayesian analogue of Schmidt-Hieber's sparse-ReLU estimation rates (Ann. Statist. 48(4), 2020 — cited, abstract
  only), where the sparsity s (number of non-zero weights) is the key parameter.

### T6 — The PFN approximates the PPD. **Partly established; weakest link.**

- Nagler (ICML 2023, cited, abstract only): PFN behaviour is explained by a frequentist reading as "pre-tuned, but
  untrained predictors"; variance vanishes if sensitivity to single samples does; bias vanishes only with
  localisation around the test point.
- Hülskamp et al. (arXiv 2610.13764, cited, abstract only): PFN error splits into prior, context and amortisation
  error; PFNs usually recover the reference PPD, but residual amortisation error persists in rare settings.
- Kobialka et al. (arXiv 2610.14989, cited, abstract only): common PFN priors are non-separable; under
  misspecification this can favour feature fit over label fit.
- No theorem found that bounds a PFN's error against the PPD when the truth is outside the prior.

---

## 3. Lemma 1: expander sparsification of low-rank incoherent layers

**Lemma 1 (proved).** Let A ∈ ℝ^{n×n} be non-negative with every row and column summing to d, so its top singular
value is d with singular vectors 𝟙/√n, and let λ = σ₂(A). Let W = Σ_{k=1}^r s_k u_k v_kᵀ (SVD). Then

  ‖W − (n/d)·(A ∘ W)‖₂ ≤ (n/d)·λ·Σ_k s_k ‖u_k‖_∞ ‖v_k‖_∞.

*Proof.* For a rank-one matrix, (A ∘ u vᵀ) = D_u A D_v with D_u = diag(u). And J ∘ u vᵀ = u vᵀ, where J = 𝟙𝟙ᵀ. So

  W − (n/d)(A ∘ W) = Σ_k s_k D_{u_k} (J − (n/d)A) D_{v_k}.

Since A𝟙 = d𝟙 and Aᵀ𝟙 = d𝟙, (n/d)A − J = (n/d)(A − (d/n)J) acts as (n/d)A on 𝟙^⊥ and as 0 on 𝟙, so
‖J − (n/d)A‖₂ = (n/d)·σ₂(A) = (n/d)λ. Finally ‖D_u X D_v‖₂ ≤ ‖u‖_∞ ‖X‖₂ ‖v‖_∞. Sum over k. ∎

**Corollary 1 (proved).** Call the singular vectors μ-incoherent if ‖u_k‖_∞, ‖v_k‖_∞ ≤ μ/√n. With a Ramanujan mask
(λ ≤ 2√(d−1)):

  ‖W − (n/d)(A ∘ W)‖₂ ≤ (2μ²/√d)·Σ_k s_k ≤ (2μ²r/√d)·‖W‖₂.

So a relative error ε needs degree **d ≥ (2μ²r/ε)², independent of the width n**. A layer of width n then needs
n·d instead of n² weights.

**Remarks.**
- The mask can be *any* matrix with constant row/column sums and small σ₂. By T4, a random mask has that property
  with high probability. So a prior that samples random sparse masks and Gaussian weights needs no luck in the mask,
  only in the ~n·d weight values. (Proved for regular masks; for TabPFN's Bernoulli masks the row sums vary, so the
  lemma needs a degree-normalised version — open, but routine.)
- The deterministic expander matches the random-sampling rate: Achlioptas & McSherry (JACM 2007; Theorem 3 as stated
  in Mahoney's Stat260 lecture 20 — cited) keep each entry with probability p ≥ (8 log n)⁴/n, rescale by 1/p, and get
  ‖A − Â‖₂ < 4b√(n/p) with b = max|A_ij|. For a rank-one W with entries of size b, ‖W‖₂ ≈ b·n, so the relative error
  is ≈ 4/√(np) = 4/√d. Same 1/√d scaling as Corollary 1.
- **Noise-like weights cannot be sparsified.** For W with i.i.d. entries of size b, ‖W‖₂ ≈ 2b√n, so the same bound
  gives relative error ≈ 2√(n/d), which is ≥ 1 unless d ≈ n. Sparsification preserves only the spectrally dominant
  part of a layer.
- Function-space error: for L layers with 1-Lipschitz activations and no biases,
  ‖f(x) − f̃(x)‖ ≤ Σ_l ‖W_l − W̃_l‖₂ ∏_{k≠l} max(‖W_k‖₂, ‖W̃_k‖₂) · ‖x‖ (standard telescoping).

---

## 4. Numerical check (measured)

`scripts/expander_lemma_check.py`: n = 512, masks = sums of d random permutation matrices, W rank 1 or 4 with random
orthonormal (incoherent) singular vectors and s_k = 1/k; noise-like W with i.i.d. N(0, 1/n) entries.

| d | λ | 2√(d−1) | rank-1 rel. error | rank-4 rel. error | Lemma 1 bound (rank 4) / ‖W‖ | noise-like rel. error |
|---|---|---|---|---|---|---|
| 4 | 3.44 | 3.46 | 2.35 | 2.40 | 17.0 | 14.6 |
| 16 | 7.78 | 7.75 | 1.10 | 1.09 | 9.6 | 5.9 |
| 64 | 15.96 | 15.87 | 0.47 | 0.49 | 4.9 | 2.8 |
| 128 | 22.35 | 22.54 | 0.37 | 0.39 | 3.5 | 2.0 |

- The bound holds in every case; it is loose by about 4–9× (the ∞-norm factors carry μ² ≈ 2 log n for random vectors).
- The low-rank error falls as ≈ 4.7/√d, as predicted.
- **At this width the lemma is useless in practice:** relative error 0.1 would need d ≈ 2,200 > n. The savings appear
  only when n ≫ 22/ε², i.e. for layers thousands wide.
- Noise-like weights stay at relative error ≥ 2 even at 25% density, as the remark predicts.

---

## 5. What TabPFN's prior actually samples (cited: Hollmann et al., ICLR 2023 version of arXiv 2207.01848, Appendix C)

Verbatim from Appendix C.1: "We instantiate a subfamily of DAGs that can be efficiently sampled from by starting with
a MLP architecture and dropping weights from it." Steps: sample layers l and hidden size h; sample weights; "drop a
random set of edges e ∈ E to yield a random DAG"; pick k feature nodes and a label node; sample noise; "Each z_i
corresponds to a sparsely connected neuron in the MLP."

From Table 5:
- MLP weight dropout ~ 0.9·Beta(a, b), a, b ~ Uniform(0.1, 5): keep probability between 0.1 and 1.
- #layers and #hidden nodes: "TNLU" — a log-uniform mean and std, then a normal **truncated at 0 and ∞**, rounded,
  plus a minimum. Layer mean up to 6 (min 2), hidden mean up to 130 (min 4). The support is therefore unbounded in
  depth and width, though the mass of very deep or wide networks is Gaussian-small.
- Activations ∈ {Tanh, Leaky ReLU, ELU, Identity}; Gaussian noise at each node; blockwise dropout optional.
- C.2.3: sparsification is deliberate — "hidden variables and the output node are influenced by fewer parameters,
  yielding more irregular patterns".
- The prior is built on Occam's razor: "simpler SCMs and BNNs (with fewer parameters) have a higher likelihood."

So for TabPFN v1: T1–T2's requirements are met *in support* (unbounded depth, non-polynomial activations, noise at
every node gives non-additive noise after propagation), and the prior is a random-sparse-mask prior, i.e. it lives
in T4's regime. **TabPFN v2 (Nature 2025) and later: not checked** — the Nature methods page could not be retrieved
(captcha); secondary sources describe a broader SCM prior with several edge-function types.

---

## 6. Assessment

What the chain establishes, conditionally:
> If the truth's network layers are wide and spectrally dominated (approximately low-rank with incoherent singular
> vectors), then a random-sparse-mask prior like TabPFN's puts mass ≈ exp(−L·n·d·log(1/δ)) near it rather than
> exp(−L·n²·log(1/δ)), with d independent of n. By T5 this gives a contraction rate governed by L·n·d.

What it does not establish:
1. **Factorisation beats expanders for exactly low-rank layers.** A rank-r layer is also a narrow bottleneck
   (n×r then r×n): 2nr weights, against n·(2μ²r/ε)² for the expander. The prior samples narrow layers too (hidden mean
   down to 5), so for low-rank truths the bottleneck route already gives better prior mass. Expanders only win for
   layers that are spectrally dominated but not exactly low-rank — a narrow regime.
2. **Full-rank, noise-like structure can't be sparsified** (measured above). For such truths sparse priors are
   misspecified, and by Kleijn & van der Vaart the posterior settles on the nearest sparse model.
3. **The binding constraint is T6, not T3.** There is no theorem bounding a PFN's error against the PPD off-prior;
   the 2026 amortisation results are empirical.
4. **At our scale (width ≈ 52) the lemma gives no savings** (measured: error 0.1 needs d ≈ 2,200).

What is new here, as far as the search went: Lemma 1 and its "any expander works" reading. Searches found expander
networks motivated by connectivity (X-Nets, Prabhu et al. 2018: guarantees on diameter and path counts, no function
approximation theorem — read from the paper text), pruning-at-initialisation studies that find the Ramanujan property
alone does not predict performance (Hoang et al., ICLR 2023 — cited, abstract only), deterministic Ramanujan
sparse architectures (Biswas et al., ICML 2024 — abstract only), and strong-lottery-ticket results (Malach et al.,
ICML 2020; Pensia et al., NeurIPS 2020: a random network O(log(dl)) wider and twice as deep contains any target —
cited, abstract only). None states an expander-mask approximation bound for weight matrices. The lemma is elementary,
so it may exist under another name (e.g. in sparse sketching); a targeted search in the sketching literature is the
next check before claiming it.

**How this relates to the lottery-ticket results.** Those go the other way: a *random dense* network contains a
sparse subnetwork approximating any target, at O(log) extra width (Pensia et al.). For a prior that samples random
networks, that is arguably the stronger support argument: TabPFN-style priors don't need the truth to be sparse,
because random wide networks already contain good sparse subnetworks. But it says nothing about prior *mass* (the
right subnetwork must still be selected), so it doesn't give a rate.

---

## 6b. Spikiness, dimension and trees versus networks

Question raised: is this a statement about the shape of high-dimensional balls — as dimension grows the ball gets
"spikier", so discrete, rule- or tree-style selectors approach it better?

- **Which ball matters.** The Euclidean ball does not get spiky: its mass concentrates in a thin shell, and a random
  unit vector is *delocalised*, ‖u‖_∞ ≈ √(2 log n / n) (concentration of measure — standard, from memory). The cube
  (ℓ∞ ball) and cross-polytope (ℓ1 ball) do get spiky relative to their inscribed balls: the cube's corners sit at
  distance √n, and the ℓ1 ball's spikes are exactly the sparse, axis-aligned vectors (the geometry behind compressed
  sensing).
- **The right parameter is coherence μ.** Delocalised structure (small μ, rotation-invariant) is what Lemma 1 needs
  and what dense mixing (networks, expanders) handles well; an axis-aligned tree needs many splits to approximate an
  oblique direction w·x with flat weights. Spiky, axis-aligned structure (large μ: a few features or a few values
  dominate) is what trees and rules capture in one split, and what sparsification by random masks *loses*, because a
  random mask misses the few large entries.
- **So dimension alone pushes the other way** (conjecture, from the above): random high-dimensional structure becomes
  flatter, which favours networks. Tree-friendly spikiness has to come from the data's semantics: meaningful axes,
  point masses, a few dominant features. The usual explanation of trees winning on tabular data is exactly this lack
  of rotation invariance (Grinsztajn et al., NeurIPS 2022 — from memory).
- **TabPFN's prior designers saw the same effect** (cited, App. C.2.3): "the average effect of input features
  regresses to the mean when the hidden dimensionality increases. We amplify differences by sampling a weight
  parameter for each input feature … we randomly sparsify connections of the graph … yielding more irregular
  patterns". Wide random networks are too flat (concentration), so the prior injects spikes on purpose.
- **Our data shows the split (measured, period-5 holdout, `docs/runs/p4-to-p5/qa_breakdown_columns.csv`).** The
  tree generator, which draws real values from leaves, wins on spiky single-column marginals: sarah (87% zeros) 0.991
  vs TabPFN-PR 0.977, mary 0.974 vs 0.962. TabPFN wins on delocalised, multi-column, multi-step structure: pairs 0.911
  vs 0.894, triples 0.801 vs 0.780, and every judge.
- **Practical consequence:** a hybrid — discrete/tree draws for spiky columns, TabPFN for the dynamics. The code path
  exists: `scripts/tabpfn_hybrid_trial.py --tabpfn-cols` chooses which columns TabPFN generates.

## 7. Tests this suggests on our data

All local, no TabPFN tokens unless stated.

1. **Spectral shape of a fitted generator.** Fit a dense MLP for each next-step conditional on period-4 training
   data; measure the effective rank and incoherence of each layer. Lemma 1 applies only if layers are spectrally
   dominated.
2. **Mask sweep.** Sparsify with random-regular masks at d = 2…64 versus random non-regular masks of equal edge count,
   and with rank-r factorisations of equal parameter count; score with the local judge and the frozen findings.
   Section 6 predicts factorisation ≥ expander ≥ non-expander at equal parameter count.
3. **Sample-size curve (tokens).** TabPFN versus HistGB as the context grows (200 → 5,000 groups). The finite-sample
   argument predicts TabPFN's lead shrinks as n grows. About 0.1M tokens per point (estimate).

## 8. Open problems

- Lemma 1 for Bernoulli masks (row sums vary): replace n/d by per-entry 1/p and control the degree fluctuations.
- Lemma 1 with biases and through the activations: quantify the per-layer error in function space for TNLU-sized
  random networks.
- T5 for TabPFN's actual prior: prior mass of an ε-ball around a fixed sparse network under Gaussian weights with
  TNLU-sampled std and Beta-distributed dropout.
- T6 off-prior: any bound on the PFN's deviation from the PPD when the truth is misspecified.
- Mixed data: KL support fails for point masses against densities; a discrete/continuous decomposition is needed.

## 9. What the loop certifies: misspecification, Box's loop and integral probability metrics

This section connects the theory above to the steering loop itself. Status labels as before; the statistical
results here are **from memory** unless marked.

### 9.1 Learning from bad starting information (misspecification)

"Outside the prior" is the formal version of starting from bad information. Two cases behave differently:

| starting information | what more data does | limit |
|---|---|---|
| wrong but covering: the truth has low but non-zero prior mass | eventually overrides the prior | the truth, at a rate set by prior mass near it (T5; cited, abstract only) |
| exclusive: the truth has zero prior mass | cannot override zero | the KL-closest model the prior allows (Kleijn & van der Vaart; cited, abstract only), held with growing confidence |

- In the exclusive case more data makes the model *more sure of the best wrong answer*: bias from misspecification
  does not average away the way measurement noise does. ("Garbage to Gold", arXiv 2603.12288, is the opposite case:
  bad data under the right model class, where averaging works.)
- A PFN adds a layer: off-prior, there is no guarantee it even lands on the KL projection (T6).
- **Our measured instance.** The TabPFN generator without the group-length input was *exclusive*: it could not
  represent "content depends on how long the group runs". Neither more data nor calibration could fix that; the
  prior-shift correction moved single-column accuracy 0.9472 → 0.9474. Adding the input widened the model family and
  moved every judge (TabPFN judge on the period-5 holdout 0.990 → 0.784). The general lesson: under exclusive
  misspecification, change the model family, don't tune within it.
- Tempered ("safe") posteriors reduce overconfidence under misspecification (Grünwald & van Ommen 2017). Our
  generator has the corresponding knob (`[generator] softmax_temperature`); expected to help calibration, not missing
  structure (conjecture, untested).

### 9.2 The steering loop is Box's loop

Box's cycle of model → criticism → revision (Box 1980), with criticism by posterior predictive checks (Gelman et al.):

| Box's loop | steering loop |
|---|---|
| model | the generator plus `steering.toml` |
| criticism: a statistic on which replicated and real data disagree | Autofit's search for a separating feature; the train-only diagnostics |
| record of the criticism | frozen findings (`[[referee]]`) |
| revision | the defender's PR |
| acceptance | the CI gate, then a human merge |

The stance is falsificationist: every generator is presumed misspecified until a recorded set of attempts to show it
fails. A successful distinguisher *proves* misspecification; a failed search is only evidence, as strong as the
search.

### 9.3 Indistinguishability as an integral probability metric

Each finding, Autofit feature or judge is a test function f from a group (one row of the wide table) to ℝ, and
defines the linear functional P ↦ E_P[f]. For a class F of test functions, the **integral probability metric** is

  d_F(P\*, P_θ) = sup_{f ∈ F} | E_{P\*} f − E_{P_θ} f |    (Müller 1997; Sriperumbudur et al. 2012).

"Indistinguishable to our judges" means d_F is small for the F the judges can express. Familiar cases:

| F | d_F |
|---|---|
| all measurable f with ‖f‖_∞ ≤ 1 | total variation |
| all 1-Lipschitz f | Wasserstein-1 (Kantorovich–Rubinstein duality) |
| unit ball of a reproducing kernel Hilbert space | maximum mean discrepancy |
| a class of neural-network discriminators | the "neural net distance" of the GAN literature |
| indicators of binned marginals of up to 3 columns | MOSTLY AI's accuracy score, 1 − mean TVD (a fixed, known F) |

Mapping to the loop:
- **Autofit approximates the supremum** over its feature space, within its experiment budget. Its gains grow with
  the budget (measured: +0.005 / +0.010 / +0.016 at 10 / 20 / 30 experiments) because a larger search reaches more of F.
- **The frozen findings are a finite class F_frozen.** The gate requires the separation on F_frozen not to grow; each
  row of the gate's per-finding table is one f's univariate AUC.
- **The classifier judges** are classifier two-sample tests (Lopez-Paz & Oquab 2017): F is whatever HistGB or TabPFN
  can fit.
- **The prize winner's selection minimises d_F over a fixed, known F** on the training data, which is why it can
  exceed the real-vs-real maximum (measured: 100.1% of max on single columns, pairs and triples).

### 9.4 Consequences

1. **A finite F never determines the distribution.** d_F = 0 implies P_θ = P\* only for convergence-determining
   classes (all bounded Lipschitz functions; characteristic kernels). A growing, recorded F approaches that only in
   the limit.
2. **Richer F costs samples.** The error in estimating d_F from n samples is governed by F's complexity (Rademacher
   complexity). Our real-vs-real floor (univariate AUC ≈ 0.50–0.52) and Autofit's increments of about one standard
   error are this estimation error. Adding tests is not free; each needs data to estimate.
3. **Matching a fixed F has a least-committal solution:** the maximum-entropy distribution with the same F-moments,
   an exponential family with F as sufficient statistics (Jaynes; Csiszár). Selecting real-like records to match F
   sits at the other extreme, which is why selection needs a separate privacy gate. A max-entropy generator would
   satisfy the tests while committing least beyond them (conjecture: the privacy-friendlier way to meet a fixed F).
4. **Goodhart, precisely.** Optimising against F_frozen makes d_{F_frozen} small and says nothing about F outside it.
   A held-out judge is a sample from outside F_frozen. Measured: steering the tree moved the steered local judge
   (0.952 → 0.866 on the period-5 holdout) but barely the held-out TabPFN judge (0.9996 → 0.990), so those gains were
   confined to F_frozen. Design rule: keep at least one strong judge out of the steering, and touch the holdout only
   at the end. The loop does both.
5. **Indistinguishable is not close in KL.** A model can pass every test in F and still put zero mass where the truth
   has mass, e.g. on a rare category combination no test looks at.
6. **Privacy is a different relation.** Fidelity is "small d_F to the *distribution*"; privacy is "*not* close to
   the *training records*" (DCR share, NNDR ratio). The two can pull against each other (consequence 3), so the
   privacy gate is separate and not steerable.

### 9.5 The certificate

What the loop certifies at period K is

> d_F(P\*, P_θ) ≤ τ for the recorded class F = F_frozen ∪ {the local judge, the TabPFN judge}, estimated on n real
> groups at the compute of those judges; the held-out TabPFN judge also fails to separate beyond its measured AUC;
> and the privacy gate passes.

As F grows this tends toward "the model family covers the truth", never reaching it. It connects to Sections 2 and 6:
"prior-typical at sample size n" (the finite-sample reading of T5) is exactly "small d_F over the functions estimable
from n samples". Suggested wording for claims elsewhere: "indistinguishable to these judges at this sample size",
not "indistinguishable".

## References

Checked status as of 2026-12-14.

| reference | used for | status |
|---|---|---|
| Hollmann et al., TabPFN, ICLR 2023 (arXiv 2207.01848), App. C, Table 5 | prior construction | cited (paper text) |
| Achlioptas & McSherry, JACM 2007 — via Mahoney, Stat260 lecture 20 (2013), Thm 3 | random sparsification bound | cited (lecture text) |
| Prabhu et al., Deep Expander Networks, ECCV 2018 (arXiv 1711.08757) | expander layers, connectivity guarantees | cited (paper text, searched) |
| Park, Yun, Lee & Shin, Minimum Width for Universal Approximation, ICLR 2021 | width bound | cited, abstract only |
| Friedman, Memoirs AMS 195 (2008); Bordenave, arXiv 1502.04482 | random regular graphs are near-Ramanujan | cited, abstract only |
| Marcus, Spielman & Srivastava, Annals of Math. 182 (2015) | bipartite Ramanujan graphs exist | cited, abstract only |
| Ghosal, Ghosh & van der Vaart, Ann. Statist. 28(2) (2000) | contraction rates | cited, abstract only |
| Kleijn & van der Vaart, arXiv math/0607023 | misspecification | cited, abstract only |
| Polson & Ročková, NeurIPS 2018 (arXiv 1803.09138) | sparse deep ReLU posterior rates | cited, abstract only |
| Schmidt-Hieber, Ann. Statist. 48(4) (2020) | sparse ReLU estimation rates | cited, abstract only |
| Nagler, ICML 2023 (arXiv 2305.11097) | PFN statistical foundations | cited, abstract only |
| Hülskamp et al., arXiv 2610.13764; Kobialka et al., arXiv 2610.14989 | PFN amortisation / separability | cited, abstract only |
| Malach et al., ICML 2020; Pensia et al., NeurIPS 2020 | strong lottery tickets | cited, abstract only |
| Hoang et al., ICLR 2023; Biswas et al., ICML 2024 | Ramanujan pruning | cited, abstract only |
| Bloem-Reddy & Teh, JMLR 2020; Kallenberg 2002 Lemma 3.22 | noise outsourcing | cited via secondary sources |
| Leshno et al. 1993; Yarotsky 2017; Lu et al. 2017; Feige & Ofek 2005; Müller et al. 2022 | universality, rates, sparse random graph spectra, PFNs | from memory |
| Box, J. R. Stat. Soc. A 143 (1980); Gelman, Meng & Stern, Statistica Sinica (1996) | Box's loop; posterior predictive checks | from memory |
| Müller, Adv. Appl. Probab. 29 (1997); Sriperumbudur et al., Electron. J. Stat. 6 (2012) | integral probability metrics; estimation | from memory |
| Lopez-Paz & Oquab, ICLR 2017 | classifier two-sample tests | from memory |
| Dwork et al., STOC 2021 (outcome indistinguishability) | indistinguishability relative to a class | from memory |
| Grünwald & van Ommen, Bayesian Analysis (2017) | safe / tempered Bayes under misspecification | from memory |
| Jaynes (1957); Csiszár (1975) | maximum entropy under moment constraints | from memory |
| Finzi et al., arXiv 2601.03220 | epiplexity (compute-bounded indistinguishability) | cited, sections 1–5.3 read |
