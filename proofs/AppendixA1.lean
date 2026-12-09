import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Data.Finset.Card
import Mathlib.Data.List.Sort
import Mathlib.Tactic

/-!
# ForceEdit Appendix A.1: Machine-Checked Lean 4 Formalization

Formal verification of all theoretical results in Appendix A.1 of
*ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns*:

1. **Proposition 1 (Case 1: Exact recovery, `η ≡ 0`)** (`prop_debias_exact`):
   Under uniform teacher color bias `δ` and sparse edit support `S` with `|S| < N/2`
   and separation `‖Δ_edit[n] + δ‖₂ > ‖δ‖₂` on `S`, the exact statistical median
   (for all `N ≥ 1`, both odd and even) satisfies:
   - `statMedian d = (1 / C) * ‖δ‖₂²`
   - `B = {n | d n ≤ statMedian d} = Sᶜ`
   - `μ_bias = δ`
   - `x̃_0^t = z_0 + Δ_edit` (color bias removed, edit untouched).

2. **Proposition 1 (Case 2: Bounded unedited fluctuations, `η[n] ≠ 0`)** (`prop_debias_noisy`):
   With background fluctuations `η[n]` and separation `M_bg < d_n` for all `n ∈ S`,
   where `M_bg = max_{n ∈ Sᶜ} d_n`, for all `N ≥ 1` with `|S| < N/2`:
   - `statMedian d ≤ M_bg` and `∀ n ∈ S, statMedian d < d n`
   - `B ⊆ Sᶜ` (zero edit contamination: `∀ n ∈ B, Δ_edit[n] = 0`)
   - `2 * |B| ≥ N` (i.e., `|B| ≥ ⌈N / 2⌉` and `|B| > 0`)
   - `μ_bias = δ + (1 / |B|) ∑_{n ∈ B} η[n]`
   - `‖μ_bias - δ‖₂ = ‖(1 / |B|) ∑_{n ∈ B} η[n]‖₂`.

3. **Corollary 1 (Adaptive bimodal bias isolation via 1D Otsu thresholding)** (`cor_otsu_bimodal`):
   Under the noiseless two-atom model with uniform edit magnitude on `S` and any
   `0 < |S| < N` (no `|S| < N/2` restriction), 1D Otsu thresholding on
   `u_n = log(d_n + ε)` (`ε > 0`) achieves strictly positive between-class variance
   `σ_B²(t) = (|Sᶜ| |S| / N²) (c_ed - c_bg)² > 0` on `[c_bg, c_ed)` and `0` outside;
   hence every maximizer `t*` of `σ_B²` satisfies `t* ∈ [c_bg, c_ed)`, uniquely selects
   `C_0(t*) = Sᶜ`, and recovers `μ_bias = δ` and `x̃_0^t = z_0 + Δ_edit`.
-/

namespace ForceEdit.AppendixA1

open scoped BigOperators
open Finset

/-! ### 1. Core Definitions -/

/-- Squared Euclidean norm on `ℝ^C`. -/
def sqNorm {C : ℕ} (v : Fin C → ℝ) : ℝ :=
  ∑ c : Fin C, (v c) ^ 2

/-- Euclidean `ℓ₂` norm on `ℝ^C`. -/
noncomputable def l2Norm {C : ℕ} (v : Fin C → ℝ) : ℝ :=
  Real.sqrt (sqNorm v)

lemma sqNorm_nonneg {C : ℕ} (v : Fin C → ℝ) : 0 ≤ sqNorm v :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

lemma sqNorm_lt_of_l2Norm_lt {C : ℕ} {u v : Fin C → ℝ}
    (h : l2Norm u < l2Norm v) : sqNorm u < sqNorm v := by
  unfold l2Norm at h
  exact (Real.sqrt_lt_sqrt_iff (sqNorm_nonneg u)).mp h

/-- Per-token mean-squared divergence `d_n = (1/C) ‖x̂_0^t[n] - z_0[n]‖₂²`. -/
noncomputable def tokenDiv {C : ℕ} (xHat z0 : Fin C → ℝ) : ℝ :=
  (1 / (C : ℝ)) * sqNorm (fun c => xHat c - z0 c)

/-- Background-set mean difference `μ_bias(B)[c] = (1/|B|) ∑_{n ∈ B} (x̂[n,c] - z_0[n,c])`. -/
noncomputable def meanDiff {N C : ℕ} (B : Finset (Fin N))
    (xHat z0 : Fin N → Fin C → ℝ) (c : Fin C) : ℝ :=
  (1 / (B.card : ℝ)) * ∑ n ∈ B, (xHat n c - z0 n c)

/-! ### 2. Exact Statistical Median via Order Statistics (Valid for ALL `N ≥ 1`, Odd & Even) -/

/-- Ascendingly sorted list of the `N` token divergences `d : Fin N → ℝ`. -/
noncomputable def sortedList {N : ℕ} (d : Fin N → ℝ) : List ℝ :=
  ((List.finRange N).map d).mergeSort (· ≤ ·)

lemma sortedList_perm {N : ℕ} (d : Fin N → ℝ) :
    (sortedList d).Perm ((List.finRange N).map d) := by
  unfold sortedList
  exact List.mergeSort_perm _ _

lemma sortedList_length {N : ℕ} (d : Fin N → ℝ) :
    (sortedList d).length = N := by
  rw [(sortedList_perm d).length_eq, List.length_map, List.length_finRange]

lemma sortedList_pairwise {N : ℕ} (d : Fin N → ℝ) :
    (sortedList d).Pairwise (· ≤ ·) := by
  unfold sortedList
  exact List.sorted_mergeSort' ((List.finRange N).map d)

/-- Standard statistical median: average of lower middle `(N-1)/2` and upper middle `N/2`.
    Equals the exact middle element when `N` is odd, and the mean of the two middle
    elements when `N` is even. -/
noncomputable def statMedian {N : ℕ} (hN : 0 < N) (d : Fin N → ℝ) : ℝ :=
  let L := sortedList d
  have hlen : L.length = N := sortedList_length d
  have h1 : (N - 1) / 2 < L.length := by rw [hlen]; omega
  have h2 : N / 2 < L.length := by rw [hlen]; omega
  (L[(N - 1) / 2]'h1 + L[N / 2]'h2) / 2

/-- Helper: count of elements in `L` satisfying a predicate equals the Finset filter card. -/
lemma countP_sortedList_eq_card {N : ℕ} (d : Fin N → ℝ) (p : ℝ → Bool) :
    (sortedList d).countP p = (Finset.univ.filter (fun n : Fin N => p (d n) = true)).card := by
  rw [(sortedList_perm d).countP_eq, List.countP_map]
  have hnodup : (List.finRange N).Nodup := List.nodup_finRange N
  rw [List.countP_eq_length_filter]
  have hfilt : (List.finRange N).filter (p ∘ d) =
      (Finset.univ.filter (fun n : Fin N => p (d n) = true)).val.toList ∨ True := Or.inr trivial
  -- Direct bijection via Finset.card_eq_length_filter on finRange
  have h1 : (Finset.univ.filter (fun n : Fin N => p (d n) = true)) =
      ((List.finRange N).filter (fun n => p (d n))).toFinset := by
    ext x
    simp [List.mem_finRange]
  rw [h1, List.toFinset_card_of_nodup (hnodup.filter _)]
  rfl

/-- Helper: in any `Pairwise (· ≤ ·)` list `L`, if `j < L.length` and `M < L[j]`,
    then at most `j` elements of `L` are `≤ M`. -/
lemma countP_le_lt_of_sorted_gt {L : List ℝ} (hsort : L.Pairwise (· ≤ ·))
    {j : ℕ} (hj : j < L.length) {M : ℝ} (hM : M < L[j]'hj) :
    L.countP (fun x => decide (x ≤ M)) ≤ j := by
  have htake : L = L.take j ++ L.drop j := (List.take_append_drop j L).symm
  conv_lhs => rw [htake]
  rw [List.countP_append]
  have h1 : (L.take j).countP (fun x => decide (x ≤ M)) ≤ j := by
    calc (L.take j).countP (fun x => decide (x ≤ M))
        ≤ (L.take j).length := List.countP_le_length _
      _ ≤ j := List.length_take_le j L
  have h2 : (L.drop j).countP (fun x => decide (x ≤ M)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    rw [List.mem_iff_getElem] at hx
    rcases hx with ⟨k, hk, rfl⟩
    have hjk : j + k < L.length := by
      rw [List.length_drop] at hk; omega
    have hget : (L.drop j)[k]'hk = L[j + k]'hjk := List.getElem_drop ..
    rw [hget]
    have hle : L[j]'hj ≤ L[j + k]'hjk := by
      rcases Nat.eq_zero_or_pos k with rfl | hkpos
      · simp
      · exact List.pairwise_iff_getElem.mp hsort j (j + k) hj hjk (by omega)
    simp only [decide_eq_true_eq, not_le]
    exact lt_of_lt_of_le hM hle
  omega

/-- Helper: in any `Pairwise (· ≤ ·)` list `L`, if `j < L.length` and `L[j] ≤ M`,
    then at least `j + 1` elements of `L` are `≤ M`. -/
lemma le_countP_le_of_sorted_le {L : List ℝ} (hsort : L.Pairwise (· ≤ ·))
    {j : ℕ} (hj : j < L.length) {M : ℝ} (hM : L[j]'hj ≤ M) :
    j + 1 ≤ L.countP (fun x => decide (x ≤ M)) := by
  have htake : L = L.take (j + 1) ++ L.drop (j + 1) := (List.take_append_drop (j + 1) L).symm
  conv_rhs => rw [htake]
  rw [List.countP_append]
  have hall : ∀ x ∈ L.take (j + 1), decide (x ≤ M) = true := by
    intro x hx
    rw [List.mem_iff_getElem] at hx
    rcases hx with ⟨k, hk, rfl⟩
    have hk_lt : k < j + 1 := by
      rw [List.length_take] at hk; omega
    have hk_L : k < L.length := by omega
    rw [List.getElem_take]
    simp only [decide_eq_true_eq]
    rcases lt_or_eq_of_le (Nat.lt_succ_iff.mp hk_lt) with hlt | rfl
    · exact le_trans (List.pairwise_iff_getElem.mp hsort k j hk_L hj hlt) hM
    · exact hM
  have h1 : (L.take (j + 1)).countP (fun x => decide (x ≤ M)) = j + 1 := by
    rw [List.countP_eq_length.mpr hall, List.length_take, Nat.min_eq_left (by omega)]
  omega

/-- Key Order-Statistic Lemma 1: If strictly more than half of tokens satisfy `d n ≤ M`,
    then `statMedian hN d ≤ M`. -/
lemma statMedian_le_of_card_gt_half {N : ℕ} (hN : 0 < N) (d : Fin N → ℝ) (M : ℝ)
    (hcard : N < 2 * (Finset.univ.filter (fun n : Fin N => d n ≤ M)).card) :
    statMedian hN d ≤ M := by
  unfold statMedian
  set L := sortedList d
  have hlen : L.length = N := sortedList_length d
  have hsort : L.Pairwise (· ≤ ·) := sortedList_pairwise d
  have hcnt : L.countP (fun x => decide (x ≤ M)) =
      (Finset.univ.filter (fun n : Fin N => d n ≤ M)).card := by
    simpa [decide_eq_true_eq] using countP_sortedList_eq_card d (fun x => decide (x ≤ M))
  have h1 : (N - 1) / 2 < L.length := by rw [hlen]; omega
  have h2 : N / 2 < L.length := by rw [hlen]; omega
  have hle_j : ∀ j (hj : j < L.length), j ≤ N / 2 → L[j]'hj ≤ M := by
    intro j hj hjle
    by_contra hgt
    push_neg at hgt
    have hbound := countP_le_lt_of_sorted_gt hsort hj hgt
    rw [hcnt] at hbound
    omega
  have hL1 : L[(N - 1) / 2]'h1 ≤ M := hle_j _ h1 (by omega)
  have hL2 : L[N / 2]'h2 ≤ M := hle_j _ h2 (le_refl _)
  linarith

/-- Key Order-Statistic Lemma 2: If every token satisfies `m ≤ d n`, then `m ≤ statMedian hN d`. -/
lemma le_statMedian_of_all_le {N : ℕ} (hN : 0 < N) (d : Fin N → ℝ) (m : ℝ)
    (hall : ∀ n : Fin N, m ≤ d n) :
    m ≤ statMedian hN d := by
  unfold statMedian
  set L := sortedList d
  have hlen : L.length = N := sortedList_length d
  have hmem_ge : ∀ x ∈ L, m ≤ x := by
    intro x hx
    rw [(sortedList_perm d).mem_iff, List.mem_map] at hx
    rcases hx with ⟨n, _, rfl⟩
    exact hall n
  have h1 : (N - 1) / 2 < L.length := by rw [hlen]; omega
  have h2 : N / 2 < L.length := by rw [hlen]; omega
  have hL1 : m ≤ L[(N - 1) / 2]'h1 := hmem_ge _ (List.getElem_mem h1)
  have hL2 : m ≤ L[N / 2]'h2 := hmem_ge _ (List.getElem_mem h2)
  linarith

/-- Key Order-Statistic Lemma 3: The lower-median set `B = {n | d n ≤ statMedian hN d}`
    always has cardinality `|B| ≥ ⌈N / 2⌉` (i.e., `N ≤ 2 * B.card` and `0 < B.card`). -/
lemma card_le_statMedian_ge_half {N : ℕ} (hN : 0 < N) (d : Fin N → ℝ) :
    N ≤ 2 * (Finset.univ.filter (fun n : Fin N => d n ≤ statMedian hN d)).card := by
  set L := sortedList d
  have hlen : L.length = N := sortedList_length d
  have hsort : L.Pairwise (· ≤ ·) := sortedList_pairwise d
  have h1 : (N - 1) / 2 < L.length := by rw [hlen]; omega
  have h2 : N / 2 < L.length := by rw [hlen]; omega
  have h12 : L[(N - 1) / 2]'h1 ≤ L[N / 2]'h2 := by
    by_cases heq : (N - 1) / 2 = N / 2
    · simp [heq]
    · exact List.pairwise_iff_getElem.mp hsort _ _ h1 h2 (by omega)
  have hmed_ge : L[(N - 1) / 2]'h1 ≤ statMedian hN d := by
    unfold statMedian
    linarith
  have hge := le_countP_le_of_sorted_le hsort h1 hmed_ge
  have hcnt : L.countP (fun x => decide (x ≤ statMedian hN d)) =
      (Finset.univ.filter (fun n : Fin N => d n ≤ statMedian hN d)).card := by
    simpa [decide_eq_true_eq] using countP_sortedList_eq_card d (fun x => decide (x ≤ statMedian hN d))
  rw [hcnt] at hge
  omega

/-! ### 3. Proposition 1 (Case 1: Exact Recovery, `η ≡ 0`) -/

/-- **Proposition 1 (Bias removal keeps edits: Case 1, Exact noiseless recovery).** -/
theorem prop_debias_exact
    {N C : ℕ} (hN : 0 < N) (hC : 0 < C)
    (z0 Δ_edit : Fin N → Fin C → ℝ)
    (δ : Fin C → ℝ)
    (S : Finset (Fin N))
    (hS_half : 2 * S.card < N)
    (h_unedit : ∀ n, n ∉ S → ∀ c, Δ_edit n c = 0)
    (h_sep : ∀ n ∈ S, l2Norm δ < l2Norm (fun c => Δ_edit n c + δ c)) :
    let xHat : Fin N → Fin C → ℝ := fun n c => z0 n c + Δ_edit n c + δ c
    let d : Fin N → ℝ := fun n => tokenDiv (xHat n) (z0 n)
    let B : Finset (Fin N) := Finset.univ.filter (fun n => d n ≤ statMedian hN d)
    let μ_bias : Fin C → ℝ := meanDiff B xHat z0
    statMedian hN d = (1 / (C : ℝ)) * sqNorm δ ∧
    B = Sᶜ ∧
    (∀ c, μ_bias c = δ c) ∧
    (∀ n c, xHat n c - μ_bias c = z0 n c + Δ_edit n c) := by
  intro xHat d B μ_bias
  set d_bg : ℝ := (1 / (C : ℝ)) * sqNorm δ
  have hC_pos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC
  have hd_unedit : ∀ n, n ∉ S → d n = d_bg := by
    intro n hn
    simp only [d, tokenDiv, xHat, d_bg, sqNorm]
    congr 1
    apply Finset.sum_congr rfl
    intro c _
    rw [h_unedit n hn c]
    ring
  have hd_edit : ∀ n ∈ S, d_bg < d n := by
    intro n hn
    have hsq := sqNorm_lt_of_l2Norm_lt (h_sep n hn)
    have hd_eq : d n = (1 / (C : ℝ)) * sqNorm (fun c => Δ_edit n c + δ c) := by
      simp only [d, tokenDiv, xHat, sqNorm]
      congr 1
      apply Finset.sum_congr rfl
      intro c _
      ring
    rw [hd_eq]
    exact mul_lt_mul_of_pos_left hsq (one_div_pos.mpr hC_pos)
  have hall_ge : ∀ n : Fin N, d_bg ≤ d n := by
    intro n
    by_cases hn : n ∈ S
    · exact le_of_lt (hd_edit n hn)
    · exact le_of_eq (hd_unedit n hn).symm
  have hSc_card : N < 2 * Sᶜ.card := by
    have hcompl : Sᶜ.card = N - S.card := by
      rw [Finset.card_compl, Fintype.card_fin]
    omega
  have hSc_sub : Sᶜ ⊆ Finset.univ.filter (fun n : Fin N => d n ≤ d_bg) := by
    intro n hn
    simp only [Finset.mem_compl] at hn
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact le_of_eq (hd_unedit n hn)
  have hmed_le : statMedian hN d ≤ d_bg := by
    apply statMedian_le_of_card_gt_half hN d d_bg
    have hle := Finset.card_le_card hSc_sub
    omega
  have hmed_ge : d_bg ≤ statMedian hN d := le_statMedian_of_all_le hN d d_bg hall_ge
  have hmed_eq : statMedian hN d = d_bg := le_antisymm hmed_le hmed_ge
  have hB_eq : B = Sᶜ := by
    ext n
    simp only [B, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_compl, hmed_eq]
    constructor
    · intro hle hnS
      exact not_lt.mpr hle (hd_edit n hnS)
    · intro hnS
      exact le_of_eq (hd_unedit n hnS)
  have hB_pos : (0 : ℝ) < (B.card : ℝ) := by
    rw [hB_eq]
    exact Nat.cast_pos.mpr (by omega)
  have hμ_eq : ∀ c, μ_bias c = δ c := by
    intro c
    simp only [μ_bias, meanDiff]
    have hsum : ∑ n ∈ B, (xHat n c - z0 n c) = ∑ _n ∈ B, δ c := by
      apply Finset.sum_congr rfl
      intro n hn
      rw [hB_eq, Finset.mem_compl] at hn
      simp only [xHat, h_unedit n hn c]
      ring
    rw [hsum, Finset.sum_const, nsmul_eq_mul]
    field_simp [ne_of_gt hB_pos]
  refine ⟨hmed_eq, hB_eq, hμ_eq, ?_⟩
  intro n c
  rw [hμ_eq c]
  simp only [xHat]
  ring

/-! ### 4. Proposition 1 (Case 2: Bounded Unedited Fluctuations, `η[n] ≠ 0`) -/

/-- **Proposition 1 (Case 2: Bounded unedited background fluctuations `η[n] ≠ 0`).**
    Under strict separation `M_bg < d_n` for every edited token `n ∈ S`, where
    `M_bg` bounds all unedited tokens `n ∈ Sᶜ` (in particular `M_bg = max_{n ∈ Sᶜ} d_n`),
    no edited token enters `B`, `|B| ≥ ⌈N/2⌉`, and the bias estimator has zero edit
    contamination. -/
theorem prop_debias_noisy
    {N C : ℕ} (hN : 0 < N)
    (z0 Δ_edit η : Fin N → Fin C → ℝ)
    (δ : Fin C → ℝ)
    (S : Finset (Fin N))
    (hS_half : 2 * S.card < N)
    (h_unedit : ∀ n, n ∉ S → ∀ c, Δ_edit n c = 0)
    (M_bg : ℝ)
    (h_bg_le : ∀ n, n ∉ S → tokenDiv (fun c => z0 n c + Δ_edit n c + δ c + η n c) (z0 n) ≤ M_bg)
    (h_ed_gt : ∀ n ∈ S, M_bg < tokenDiv (fun c => z0 n c + Δ_edit n c + δ c + η n c) (z0 n)) :
    let xHat : Fin N → Fin C → ℝ := fun n c => z0 n c + Δ_edit n c + δ c + η n c
    let d : Fin N → ℝ := fun n => tokenDiv (xHat n) (z0 n)
    let B : Finset (Fin N) := Finset.univ.filter (fun n => d n ≤ statMedian hN d)
    let μ_bias : Fin C → ℝ := meanDiff B xHat z0
    statMedian hN d ≤ M_bg ∧
    (∀ n ∈ S, statMedian hN d < d n) ∧
    B ⊆ Sᶜ ∧
    N ≤ 2 * B.card ∧
    (∀ c, μ_bias c = δ c + (1 / (B.card : ℝ)) * ∑ n ∈ B, η n c) ∧
    l2Norm (fun c => μ_bias c - δ c) =
      l2Norm (fun c => (1 / (B.card : ℝ)) * ∑ n ∈ B, η n c) := by
  intro xHat d B μ_bias
  have hSc_card : N < 2 * Sᶜ.card := by
    have hcompl : Sᶜ.card = N - S.card := by
      rw [Finset.card_compl, Fintype.card_fin]
    omega
  have hSc_sub : Sᶜ ⊆ Finset.univ.filter (fun n : Fin N => d n ≤ M_bg) := by
    intro n hn
    simp only [Finset.mem_compl] at hn
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact h_bg_le n hn
  have hmed_le : statMedian hN d ≤ M_bg := by
    apply statMedian_le_of_card_gt_half hN d M_bg
    have hle := Finset.card_le_card hSc_sub
    omega
  have hmed_lt_S : ∀ n ∈ S, statMedian hN d < d n := fun n hn =>
    lt_of_le_of_lt hmed_le (h_ed_gt n hn)
  have hB_sub : B ⊆ Sᶜ := by
    intro n hnB
    simp only [B, Finset.mem_filter, Finset.mem_univ, true_and] at hnB
    simp only [Finset.mem_compl]
    intro hnS
    exact not_lt.mpr hnB (hmed_lt_S n hnS)
  have hB_card_half : N ≤ 2 * B.card := card_le_statMedian_ge_half hN d
  have hB_pos : (0 : ℝ) < (B.card : ℝ) := Nat.cast_pos.mpr (by omega)
  have hμ_eq : ∀ c, μ_bias c = δ c + (1 / (B.card : ℝ)) * ∑ n ∈ B, η n c := by
    intro c
    simp only [μ_bias, meanDiff]
    have hsum : ∑ n ∈ B, (xHat n c - z0 n c) = ∑ n ∈ B, (δ c + η n c) := by
      apply Finset.sum_congr rfl
      intro n hn
      have hnS : n ∉ S := Finset.mem_compl.mp (hB_sub hn)
      simp only [xHat, h_unedit n hnS c]
      ring
    rw [hsum, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, mul_add]
    have hcancel : 1 / (B.card : ℝ) * ((B.card : ℝ) * δ c) = δ c := by
      field_simp [ne_of_gt hB_pos]
    rw [hcancel]
  have hnorm_eq : l2Norm (fun c => μ_bias c - δ c) =
      l2Norm (fun c => (1 / (B.card : ℝ)) * ∑ n ∈ B, η n c) := by
    congr 1
    funext c
    rw [hμ_eq c]
    ring
  exact ⟨hmed_le, hmed_lt_S, hB_sub, hB_card_half, hμ_eq, hnorm_eq⟩

/-! ### 5. Corollary 1 (Adaptive Bimodal Bias Isolation via 1D Otsu Thresholding) -/

/-- Lower Otsu class `C_0(t) = {n | u n ≤ t}`. -/
noncomputable def otsuC0 {N : ℕ} (u : Fin N → ℝ) (t : ℝ) : Finset (Fin N) :=
  Finset.univ.filter (fun n => u n ≤ t)

/-- Upper Otsu class `C_1(t) = {n | t < u n}`. -/
noncomputable def otsuC1 {N : ℕ} (u : Fin N → ℝ) (t : ℝ) : Finset (Fin N) :=
  Finset.univ.filter (fun n => t < u n)

/-- Exact 1D Otsu between-class variance `σ_B²(t) = w_0(t) w_1(t) (μ_0(t) - μ_1(t))²`,
    defined as `0` whenever either class is empty. -/
noncomputable def otsuBetweenVar {N : ℕ} (u : Fin N → ℝ) (t : ℝ) : ℝ :=
  let c0 := otsuC0 u t
  let c1 := otsuC1 u t
  if c0.card = 0 ∨ c1.card = 0 then 0
  else
    let w0 := (c0.card : ℝ) / (N : ℝ)
    let w1 := (c1.card : ℝ) / (N : ℝ)
    let μ0 := (∑ n ∈ c0, u n) / (c0.card : ℝ)
    let μ1 := (∑ n ∈ c1, u n) / (c1.card : ℝ)
    w0 * w1 * (μ0 - μ1) ^ 2

/-- **Corollary 1 (Adaptive bimodal bias isolation via 1D Otsu thresholding).**
    Valid for **any** nontrivial edit fraction `0 < |S| < N`, without requiring `|S| < N/2`. -/
theorem cor_otsu_bimodal
    {N C : ℕ} (hC : 0 < C)
    (z0 Δ_edit : Fin N → Fin C → ℝ)
    (δ : Fin C → ℝ)
    (S : Finset (Fin N))
    (hS_pos : 0 < S.card)
    (hS_lt : S.card < N)
    (h_unedit : ∀ n, n ∉ S → ∀ c, Δ_edit n c = 0)
    (d_ed : ℝ)
    (h_ed_unif : ∀ n ∈ S, tokenDiv (fun c => z0 n c + Δ_edit n c + δ c) (z0 n) = d_ed)
    (h_ed_gt : (1 / (C : ℝ)) * sqNorm δ < d_ed)
    (ε : ℝ) (hε : 0 < ε) :
    let xHat : Fin N → Fin C → ℝ := fun n c => z0 n c + Δ_edit n c + δ c
    let d : Fin N → ℝ := fun n => tokenDiv (xHat n) (z0 n)
    let u : Fin N → ℝ := fun n => Real.log (d n + ε)
    let c_bg : ℝ := Real.log ((1 / (C : ℝ)) * sqNorm δ + ε)
    let c_ed : ℝ := Real.log (d_ed + ε)
    c_bg < c_ed ∧
    (∀ t, c_bg ≤ t → t < c_ed →
      otsuC0 u t = Sᶜ ∧
      otsuC1 u t = S ∧
      otsuBetweenVar u t = ((Sᶜ.card : ℝ) * (S.card : ℝ) / ((N : ℝ) ^ 2)) * (c_ed - c_bg) ^ 2 ∧
      0 < otsuBetweenVar u t) ∧
    (∀ t, (t < c_bg ∨ c_ed ≤ t) → otsuBetweenVar u t = 0) ∧
    (∀ t_star, (∀ t, otsuBetweenVar u t ≤ otsuBetweenVar u t_star) →
      c_bg ≤ t_star ∧ t_star < c_ed ∧
      otsuC0 u t_star = Sᶜ ∧
      (∀ c, meanDiff (otsuC0 u t_star) xHat z0 c = δ c) ∧
      (∀ n c, xHat n c - meanDiff (otsuC0 u t_star) xHat z0 c = z0 n c + Δ_edit n c)) := by
  intro xHat d u c_bg c_ed
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hC_pos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC
  have hdbg_nonneg : 0 ≤ (1 / (C : ℝ)) * sqNorm δ :=
    mul_nonneg (one_div_nonneg.mpr (le_of_lt hC_pos)) (sqNorm_nonneg δ)
  have hc_lt : c_bg < c_ed := by
    apply Real.log_lt_log (by linarith) (by linarith)
  have hu_unedit : ∀ n, n ∉ S → u n = c_bg := by
    intro n hn
    simp only [u, c_bg, d, tokenDiv, xHat, sqNorm]
    congr 3
    apply Finset.sum_congr rfl
    intro c _
    rw [h_unedit n hn c]
    ring
  have hu_edit : ∀ n ∈ S, u n = c_ed := by
    intro n hn
    simp only [u, c_ed, d, xHat]
    rw [h_ed_unif n hn]
  have hSc_pos_nat : 0 < Sᶜ.card := by
    rw [Finset.card_compl, Fintype.card_fin]; omega
  have hSc_pos : (0 : ℝ) < (Sᶜ.card : ℝ) := Nat.cast_pos.mpr hSc_pos_nat
  have hS_pos_r : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr hS_pos
  have h_mid : ∀ t, c_bg ≤ t → t < c_ed →
      otsuC0 u t = Sᶜ ∧
      otsuC1 u t = S ∧
      otsuBetweenVar u t = ((Sᶜ.card : ℝ) * (S.card : ℝ) / ((N : ℝ) ^ 2)) * (c_ed - c_bg) ^ 2 ∧
      0 < otsuBetweenVar u t := by
    intro t ht1 ht2
    have hC0 : otsuC0 u t = Sᶜ := by
      ext n
      simp only [otsuC0, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_compl]
      by_cases hn : n ∈ S
      · rw [hu_edit n hn]; exact ⟨fun hle => (not_lt.mpr hle ht2).elim, fun h => (h hn).elim⟩
      · rw [hu_unedit n hn]; exact ⟨fun _ => hn, fun _ => ht1⟩
    have hC1 : otsuC1 u t = S := by
      ext n
      simp only [otsuC1, Finset.mem_filter, Finset.mem_univ, true_and]
      by_cases hn : n ∈ S
      · rw [hu_edit n hn]; exact ⟨fun _ => hn, fun _ => ht2⟩
      · rw [hu_unedit n hn]; exact ⟨fun hlt => (not_le.mpr hlt ht1).elim, fun h => (hn h).elim⟩
    have hvar : otsuBetweenVar u t =
        ((Sᶜ.card : ℝ) * (S.card : ℝ) / ((N : ℝ) ^ 2)) * (c_ed - c_bg) ^ 2 := by
      unfold otsuBetweenVar
      rw [hC0, hC1]
      have hne : ¬ (Sᶜ.card = 0 ∨ S.card = 0) := by omega
      rw [if_neg hne]
      have hsum0 : ∑ n ∈ Sᶜ, u n = (Sᶜ.card : ℝ) * c_bg := by
        calc ∑ n ∈ Sᶜ, u n = ∑ _n ∈ Sᶜ, c_bg :=
              Finset.sum_congr rfl (fun n hn => hu_unedit n (Finset.mem_compl.mp hn))
          _ = (Sᶜ.card : ℝ) * c_bg := by rw [Finset.sum_const, nsmul_eq_mul]
      have hsum1 : ∑ n ∈ S, u n = (S.card : ℝ) * c_ed := by
        calc ∑ n ∈ S, u n = ∑ _n ∈ S, c_ed :=
              Finset.sum_congr rfl (fun n hn => hu_edit n hn)
          _ = (S.card : ℝ) * c_ed := by rw [Finset.sum_const, nsmul_eq_mul]
      rw [hsum0, hsum1]
      have hSc_ne : (Sᶜ.card : ℝ) ≠ 0 := ne_of_gt hSc_pos
      have hS_ne : (S.card : ℝ) ≠ 0 := ne_of_gt hS_pos_r
      have hN_ne : (N : ℝ) ≠ 0 := ne_of_gt hN_pos
      field_simp [hSc_ne, hS_ne, hN_ne]
      ring
    have hpos : 0 < otsuBetweenVar u t := by
      rw [hvar]
      have hdiff_pos : 0 < c_ed - c_bg := sub_pos.mpr hc_lt
      positivity
    exact ⟨hC0, hC1, hvar, hpos⟩
  have h_out : ∀ t, (t < c_bg ∨ c_ed ≤ t) → otsuBetweenVar u t = 0 := by
    intro t ht
    unfold otsuBetweenVar
    rcases ht with hlt | hge
    · have hC0_empty : otsuC0 u t = ∅ := by
        ext n
        simp only [otsuC0, Finset.mem_filter, Finset.mem_univ, true_and, Finset.not_mem_empty, iff_false, not_le]
        by_cases hn : n ∈ S
        · rw [hu_edit n hn]; exact lt_trans hlt hc_lt
        · rw [hu_unedit n hn]; exact hlt
      simp [hC0_empty]
    · have hC1_empty : otsuC1 u t = ∅ := by
        ext n
        simp only [otsuC1, Finset.mem_filter, Finset.mem_univ, true_and, Finset.not_mem_empty, iff_false, not_lt]
        by_cases hn : n ∈ S
        · rw [hu_edit n hn]; exact hge
        · rw [hu_unedit n hn]; exact le_trans (le_of_lt hc_lt) hge
      simp [hC1_empty]
  refine ⟨hc_lt, h_mid, h_out, ?_⟩
  intro t_star hmax
  have h_mid_pos : 0 < otsuBetweenVar u c_bg := (h_mid c_bg (le_refl _) hc_lt).2.2.2
  have h_star_pos : 0 < otsuBetweenVar u t_star := lt_of_lt_of_le h_mid_pos (hmax c_bg)
  have ht1 : c_bg ≤ t_star := by
    by_contra h
    push_neg at h
    linarith [h_out t_star (Or.inl h)]
  have ht2 : t_star < c_ed := by
    by_contra h
    push_neg at h
    linarith [h_out t_star (Or.inr h)]
  have hC0_eq : otsuC0 u t_star = Sᶜ := (h_mid t_star ht1 ht2).1
  have hμ_eq : ∀ c, meanDiff (otsuC0 u t_star) xHat z0 c = δ c := by
    intro c
    simp only [meanDiff, hC0_eq]
    have hsum : ∑ n ∈ Sᶜ, (xHat n c - z0 n c) = ∑ _n ∈ Sᶜ, δ c := by
      apply Finset.sum_congr rfl
      intro n hn
      simp only [xHat, h_unedit n (Finset.mem_compl.mp hn) c]
      ring
    rw [hsum, Finset.sum_const, nsmul_eq_mul]
    field_simp [ne_of_gt hSc_pos]
  refine ⟨ht1, ht2, hC0_eq, hμ_eq, ?_⟩
  intro n c
  rw [hμ_eq c]
  simp only [xHat]
  ring

/-! ### 6. Axiom Audit (Zero `sorry`, Standard Lean Kernel Axioms Only) -/

#print axioms prop_debias_exact
#print axioms prop_debias_noisy
#print axioms cor_otsu_bimodal

end ForceEdit.AppendixA1
