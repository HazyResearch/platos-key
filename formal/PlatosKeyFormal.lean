/-
  PlatosKeyFormal.lean

  Standalone, zero-dependency Lean 4 formalization of three structural theorems
  underlying Plato's Key ("Plato's Key: The Shared Geometry of Language Models",
  arXiv:2612.33762):

  1. **RMS vs. Least-Squares Scale Shrinkage & Downstream Logit-Margin Preservation**
     (`platos_key_rms_norm_exact_vs_ls_shrinkage`,
      `ls_shrinkage_inverts_argmax_and_starves_softmax`):
     Proves why `PlatosKey` Eq. (1) (`s_rms = ‖Y‖_F / ‖X‖_F` in `maps.py`) and
     `RescaledBaseMap` outperform MSE-optimal `TraceProcrustes` (`s_trace = Tr(S) / ‖X‖_F²`)
     and unrescaled Ridge/MLP regressions (Table 4): under imperfect cross-model correlation
     `ρ < 1`, Euclidean MSE minimization shrinks predicted norm by `ρ` (`‖s_trace u‖² < ‖y‖²`),
     which can invert greedy `argmax` against unpatched competitor/context logits and strictly
     starve target Softmax probability.

  2. **Multi-Model `GPAHub` Leave-One-Out Variance Inversion, Gauss–Markov Consensus
     Optimality, & Multi-Donor Dark-Memory Elicitation**
     (`leave_one_out_variance_inversion_exact`,
      `gauss_markov_precision_consensus_global_optimum`,
      `multi_donor_consensus_recovers_dark_memory`):
     Proves exact closed-form recovery of per-model noise variances `σ_m²` from leave-one-out
     hub residuals for `M ≥ 3` models (`shared_space.py:estimate_loo_view_variances`), proves
     that inverse-variance consensus weights uniquely achieve the global minimum variance
     `1 / ∑_m (1 / σ_m²)` (strictly beating *every* individual donor model when `M ≥ 2` and
     strictly beating uniform `1 / M` averaging whenever model noise variances differ), and
     proves zero-shot dark-memory threshold recovery (`dark_memories.py`).

  3. **Schur Harmonic Non-Intertwinability of Post-RoPE KV Caches vs. Position-Free
     Residual-Stream Alignment**
     (`schur_post_rope_kv_intertwiner_trivial`,
      `residual_stream_platos_key_position_invariant`):
     Proves via Schur's Lemma on `SO(2)` rotary planes that whenever two models have distinct
     rotary cosines `cos(p ω_A) ≠ cos(p ω_B)` at any token position `p` (e.g., rotary bases
     `10^4` vs. `5×10^5` vs. `10^6` across the 12-model panel), the **only** position-invariant
     linear post-RoPE KV translator `T` satisfying `T R_A(p) = R_B(p) T` is `T = 0`, whereas
     pre-attention residual-stream alignment (`site="resid"`) preserves scaled centered inner
     products independently of sequence position.

  Builds standalone in Lean 4 (`lake build`) with zero external dependencies, zero `sorry`s,
  and zero custom axioms.
-/

namespace PlatosKeyFormal

/-! ============================================================================
    ORDERED ANALYTIC SCALAR FIELD & FINITE LINEAR ALGEBRA PRELIMINARIES
    ============================================================================ -/

/-- Ordered scalar field equipped with `exp` (modeling ℝ) and `grind` field automation. -/
class ScalarField (F : Type u)
    extends Lean.Grind.Field F, LE F, LT F where
  exp : F → F
  decLe : DecidableRel (· ≤ · : F → F → Prop)
  le_refl : ∀ (a : F), a ≤ a
  le_trans : ∀ {a b c : F}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : F}, a ≤ b → b ≤ a → a = b
  le_total : ∀ (a b : F), a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ (a b : F), a < b ↔ a ≤ b ∧ ¬(b ≤ a)
  add_le_add_left : ∀ {a b : F} (c : F), a ≤ b → c + a ≤ c + b
  add_lt_add_left : ∀ {a b : F} (c : F), a < b → c + a < c + b
  mul_nonneg : ∀ {a b : F}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  mul_pos : ∀ {a b : F}, 0 < a → 0 < b → 0 < a * b
  zero_lt_one : (0 : F) < 1
  inv_pos : ∀ {a : F}, 0 < a → 0 < a⁻¹
  exp_add : ∀ (a b : F), exp (a + b) = exp a * exp b
  exp_pos : ∀ (a : F), 0 < exp a
  exp_ge_one_add : ∀ (a : F), 1 + a ≤ exp a

namespace ScalarField

variable {F : Type u} [ScalarField F]

instance instDecidableLE : DecidableRel (· ≤ · : F → F → Prop) :=
  ScalarField.decLe

def ofNatScalar (n : Nat) : F :=
  @OfNat.ofNat F n (Lean.Grind.Semiring.ofNat n)

theorem ofNat_zero : (ofNatScalar 0 : F) = 0 := rfl

theorem ofNatScalar_succ (n : Nat) : (ofNatScalar (n + 1) : F) = ofNatScalar n + 1 :=
  Lean.Grind.Semiring.ofNat_succ n

export Lean.Grind.Semiring (add_assoc add_comm add_zero mul_assoc one_mul mul_one
  left_distrib right_distrib zero_mul mul_zero)
export Lean.Grind.CommSemiring (mul_comm)
export Lean.Grind.Ring (sub_eq_add_neg)
export Lean.Grind.Field (zero_ne_one inv_zero mul_inv_cancel div_eq_mul_inv)

theorem zero_add (a : F) : 0 + a = a := by rw [add_comm, add_zero]
theorem add_left_neg (a : F) : -a + a = 0 := Lean.Grind.Ring.neg_add_cancel a
theorem add_right_neg (a : F) : a + -a = 0 := by rw [add_comm, add_left_neg]

theorem le_of_lt {a b : F} (h : a < b) : a ≤ b :=
  ((lt_iff_le_not_le a b).mp h).1

theorem lt_irrefl (a : F) (h : a < a) : False :=
  ((lt_iff_le_not_le a a).mp h).2 (le_refl a)

theorem ne_of_gt {a b : F} (h : b < a) : a ≠ b := by
  intro hab; subst hab; exact lt_irrefl a h

theorem pos_ne_zero {a : F} (h : 0 < a) : a ≠ 0 := ne_of_gt h

theorem add_le_add_right {a b : F} (c : F) (h : a ≤ b) : a + c ≤ b + c := by
  rw [add_comm a c, add_comm b c]; exact add_le_add_left c h

theorem add_lt_add_right {a b : F} (c : F) (h : a < b) : a + c < b + c := by
  rw [add_comm a c, add_comm b c]; exact add_lt_add_left c h

theorem lt_of_lt_of_le {a b c : F} (hab : a < b) (hbc : b ≤ c) : a < c := by
  rw [lt_iff_le_not_le] at hab ⊢
  exact ⟨le_trans hab.1 hbc, fun hca => hab.2 (le_trans hbc hca)⟩

theorem lt_of_le_of_lt {a b c : F} (hab : a ≤ b) (hbc : b < c) : a < c := by
  rw [lt_iff_le_not_le] at hbc ⊢
  exact ⟨le_trans hab hbc.1, fun hca => hbc.2 (le_trans hca hab)⟩

theorem lt_trans {a b c : F} (hab : a < b) (hbc : b < c) : a < c :=
  lt_of_lt_of_le hab (le_of_lt hbc)

theorem add_nonneg {a b : F} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h1 : 0 ≤ 0 + b := by rw [zero_add]; exact hb
  exact le_trans h1 (add_le_add_right b ha)

theorem add_pos_of_pos_of_nonneg {a b : F} (ha : 0 < a) (hb : 0 ≤ b) : 0 < a + b := by
  have h1 : 0 < a + 0 := by rw [add_zero]; exact ha
  exact lt_of_lt_of_le h1 (add_le_add_left a hb)

theorem sub_pos_of_lt {a b : F} (h : a < b) : 0 < b - a := by
  have ha := add_lt_add_right (-a) h
  have hl : a + -a = 0 := add_right_neg a
  have hr : b + -a = b - a := (sub_eq_add_neg b a).symm
  rw [hl, hr] at ha
  exact ha

theorem sub_nonneg_of_le {a b : F} (h : a ≤ b) : 0 ≤ b - a := by
  have ha := add_le_add_right (-a) h
  have hl : a + -a = 0 := add_right_neg a
  have hr : b + -a = b - a := (sub_eq_add_neg b a).symm
  rw [hl, hr] at ha
  exact ha

theorem le_of_sub_nonneg {a b : F} (h : 0 ≤ b - a) : a ≤ b := by
  have ha := add_le_add_right a h
  have hl : (0 : F) + a = a := zero_add a
  have hr : (b - a) + a = b := by grind
  rw [hl, hr] at ha
  exact ha

theorem lt_of_sub_pos {a b : F} (h : 0 < b - a) : a < b := by
  have ha := add_lt_add_right a h
  have hl : (0 : F) + a = a := zero_add a
  have hr : (b - a) + a = b := by grind
  rw [hl, hr] at ha
  exact ha

theorem div_pos {a b : F} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [div_eq_mul_inv]; exact mul_pos ha (inv_pos hb)

theorem div_nonneg {a b : F} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [div_eq_mul_inv]; exact mul_nonneg ha (le_of_lt (inv_pos hb))

theorem sq_nonneg (a : F) : 0 ≤ a * a := by
  rcases le_total 0 a with ha | ha
  · exact mul_nonneg ha ha
  · have hna : 0 ≤ -a := by
      have h := add_le_add_right (-a) ha
      rw [add_right_neg, zero_add] at h
      exact h
    have heq : (-a) * (-a) = a * a := by grind
    rw [← heq]
    exact mul_nonneg hna hna

theorem sq_pos_of_ne_zero {a : F} (ha : a ≠ 0) : 0 < a * a := by
  have hnn : 0 ≤ a * a := sq_nonneg a
  have hne : a * a ≠ 0 := by grind
  rw [lt_iff_le_not_le]
  exact ⟨hnn, fun hle => hne (le_antisymm hle hnn)⟩

theorem mul_lt_mul_of_pos_left {a b c : F} (hc : 0 < c) (hab : a < b) :
    c * a < c * b := by
  apply lt_of_sub_pos
  have heq : c * b - c * a = c * (b - a) := by grind
  rw [heq]
  exact mul_pos hc (sub_pos_of_lt hab)

theorem mul_lt_mul_of_pos_right {a b c : F} (hab : a < b) (hc : 0 < c) :
    a * c < b * c := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_lt_mul_of_pos_left hc hab

theorem ofNat_pos : ∀ {n : Nat}, 0 < n → (0 : F) < ofNatScalar n
  | 1, _ => by
    rw [ofNatScalar_succ, ofNat_zero, zero_add]
    exact zero_lt_one
  | n + 2, _ => by
    rw [ofNatScalar_succ]
    exact add_pos_of_pos_of_nonneg (ofNat_pos (by omega : 0 < n + 1)) (le_of_lt zero_lt_one)

theorem exp_strict_mono {a b : F} (hab : a < b) : exp a < exp b := by
  have hdiff : 0 < b - a := sub_pos_of_lt hab
  have h1 : 1 < 1 + (b - a) := by
    have h := add_lt_add_left (1 : F) hdiff
    rw [add_zero] at h
    exact h
  have h2 : 1 < exp (b - a) := lt_of_lt_of_le h1 (exp_ge_one_add (b - a))
  have hm := mul_lt_mul_of_pos_left (exp_pos a) h2
  rw [mul_one, ← exp_add] at hm
  have hsum : a + (b - a) = b := by grind
  rw [hsum] at hm
  exact hm

def absVal (a : F) : F :=
  if 0 ≤ a then a else -a

end ScalarField

open ScalarField

section LinearAlgebra

variable {F : Type u} [ScalarField F]

abbrev Vec (F : Type u) (d : Nat) := Fin d → F
abbrev Mat (F : Type u) (r c : Nat) := Fin r → Fin c → F

def finSum : {n : Nat} → (Fin n → F) → F
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (0 : F)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih, add_zero]

theorem finSum_congr {n : Nat} {f g : Fin n → F} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_add {n : Nat} (f g : Fin n → F) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp only [finSum, add_zero]
  | succ n ih =>
    simp only [finSum, ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    grind

theorem finSum_sub {n : Nat} (f g : Fin n → F) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero =>
    simp only [finSum]
    grind
  | succ n ih =>
    simp only [finSum, ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    grind

theorem mul_finSum {n : Nat} (c : F) (f : Fin n → F) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp only [finSum, mul_zero]
  | succ n ih =>
    simp only [finSum, ih (fun i => f i.castSucc)]
    grind

theorem finSum_mul {n : Nat} (f : Fin n → F) (c : F) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp only [finSum, zero_mul]
  | succ n ih =>
    simp only [finSum, ih (fun i => f i.castSucc)]
    grind

theorem finSum_const (n : Nat) (c : F) :
    finSum (fun _ : Fin n => c) = ofNatScalar n * c := by
  induction n with
  | zero => simp only [finSum, ofNat_zero, zero_mul]
  | succ n ih =>
    simp only [finSum, ih, ofNatScalar_succ]
    grind

theorem finSum_nonneg {n : Nat} {f : Fin n → F} (hf : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f := by
  induction n with
  | zero => exact le_refl 0
  | succ n ih =>
    simp only [finSum]
    exact add_nonneg (ih (fun i => hf i.castSucc)) (hf (Fin.last n))

theorem single_le_finSum_of_nonneg {n : Nat} {f : Fin n → F}
    (hf : ∀ i, 0 ≤ f i) (k : Fin n) : f k ≤ finSum f := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [finSum]
    by_cases hk : k.val < n
    · let k' : Fin n := ⟨k.val, hk⟩
      have hkeq : k'.castSucc = k := Fin.ext rfl
      rw [← hkeq]
      have h1 := ih (fun i => hf i.castSucc) k'
      have h2 := add_le_add_left (finSum (fun i : Fin n => f i.castSucc)) (hf (Fin.last n))
      rw [add_zero] at h2
      exact le_trans h1 h2
    · have hlast : k = Fin.last n := by
        apply Fin.ext
        have hkl := k.isLt
        change k.val = n
        omega
      rw [hlast]
      have h1 := add_le_add_right (f (Fin.last n)) (finSum_nonneg (fun i : Fin n => hf i.castSucc))
      rw [zero_add] at h1
      exact h1

theorem two_entries_le_finSum {n : Nat} {f : Fin n → F}
    (hf : ∀ i, 0 ≤ f i) {a b : Fin n} (hab : a ≠ b) :
    f a + f b ≤ finSum f := by
  induction n with
  | zero => exact Fin.elim0 a
  | succ n ih =>
    simp only [finSum]
    by_cases ha : a.val < n <;> by_cases hb : b.val < n
    · let a' : Fin n := ⟨a.val, ha⟩
      let b' : Fin n := ⟨b.val, hb⟩
      have hne' : a' ≠ b' := by
        intro h
        have hv : a'.val = b'.val := congrArg Fin.val h
        exact hab (Fin.ext hv)
      have ha_eq : a'.castSucc = a := Fin.ext rfl
      have hb_eq : b'.castSucc = b := Fin.ext rfl
      rw [← ha_eq, ← hb_eq]
      have h1 := ih (fun i => hf i.castSucc) hne'
      have h2 := add_le_add_left (finSum (fun i : Fin n => f i.castSucc)) (hf (Fin.last n))
      rw [add_zero] at h2
      exact le_trans h1 h2
    · let a' : Fin n := ⟨a.val, ha⟩
      have ha_eq : a'.castSucc = a := Fin.ext rfl
      have hb_eq : b = Fin.last n := by
        apply Fin.ext
        have hbl := b.isLt
        change b.val = n
        omega
      rw [← ha_eq, hb_eq]
      exact add_le_add_right (f (Fin.last n))
        (single_le_finSum_of_nonneg (fun i : Fin n => hf i.castSucc) a')
    · let b' : Fin n := ⟨b.val, hb⟩
      have hb_eq : b'.castSucc = b := Fin.ext rfl
      have ha_eq : a = Fin.last n := by
        apply Fin.ext
        have hal := a.isLt
        change a.val = n
        omega
      rw [ha_eq, ← hb_eq, add_comm (f (Fin.last n)) (f b'.castSucc)]
      exact add_le_add_right (f (Fin.last n))
        (single_le_finSum_of_nonneg (fun i : Fin n => hf i.castSucc) b')
    · have hal := a.isLt
      have hbl := b.isLt
      exact False.elim (hab (Fin.ext (by omega)))

theorem finSum_pos_of_exists_pos {n : Nat} {f : Fin n → F}
    (hf_nn : ∀ i, 0 ≤ f i) {k : Fin n} (hpos : 0 < f k) :
    0 < finSum f :=
  lt_of_lt_of_le hpos (single_le_finSum_of_nonneg hf_nn k)

def dot {d : Nat} (u v : Vec F d) : F :=
  finSum (fun i : Fin d => u i * v i)

def sqNorm {d : Nat} (u : Vec F d) : F :=
  dot u u

def smul {d : Nat} (s : F) (u : Vec F d) : Vec F d :=
  fun i => s * u i

def vadd {d : Nat} (u v : Vec F d) : Vec F d :=
  fun i => u i + v i

def vsub {d : Nat} (u v : Vec F d) : Vec F d :=
  fun i => u i - v i

def matVec {r c : Nat} (A : Mat F r c) (x : Vec F c) : Vec F r :=
  fun i => dot (A i) x

def matMul {r m c : Nat} (A : Mat F r m) (B : Mat F m c) : Mat F r c :=
  fun i k => finSum (fun j : Fin m => A i j * B j k)

def IsOrthogonal {d : Nat} (R : Mat F d d) : Prop :=
  ∀ u v : Vec F d, dot (matVec R u) (matVec R v) = dot u v

theorem sqNorm_nonneg {d : Nat} (u : Vec F d) : 0 ≤ sqNorm u :=
  finSum_nonneg (fun i => sq_nonneg (u i))

theorem sqNorm_smul {d : Nat} (s : F) (u : Vec F d) :
    sqNorm (smul s u) = (s * s) * sqNorm u := by
  unfold sqNorm dot smul
  have h : (fun i : Fin d => (s * u i) * (s * u i)) =
      (fun i : Fin d => (s * s) * (u i * u i)) := by
    funext i; grind
  rw [h, mul_finSum]


/-! ============================================================================
    PART I: `Eq. 1` SCALED PROCRUSTES (`s_rms` VS. `s_trace`) &
            DOWNSTREAM SOFTMAX / ARGMAX MARGIN STARVATION
    ============================================================================ -/

/-- General Cauchy–Schwarz inequality `⟨u, y⟩² ≤ ‖u‖² * ‖y‖²` in ordered-field arithmetic. -/
theorem cauchy_schwarz_sq {d : Nat} (u y : Vec F d) :
    dot u y * dot u y ≤ sqNorm u * sqNorm y := by
  let B : F := sqNorm y
  by_cases hB0 : B = 0
  · have hy0 : ∀ i : Fin d, y i = 0 := by
      intro i
      have hle : y i * y i ≤ B := single_le_finSum_of_nonneg (fun j => sq_nonneg (y j)) i
      rw [hB0] at hle
      have hsq0 : y i * y i = 0 := le_antisymm hle (sq_nonneg (y i))
      by_cases hyi : y i = 0
      · exact hyi
      · have hne : y i * y i ≠ 0 := by grind
        exact False.elim (hne hsq0)
    have hdot0 : dot u y = 0 := by
      unfold dot
      have hz : (fun i : Fin d => u i * y i) = (fun _ => (0 : F)) := by
        funext i; rw [hy0 i, mul_zero]
      rw [hz, finSum_zero]
    rw [hdot0]
    change (0 : F) * 0 ≤ sqNorm u * B
    rw [hB0, mul_zero, mul_zero]
    exact le_refl 0
  · have hB_nn : 0 ≤ B := sqNorm_nonneg y
    have hB_pos : 0 < B := by
      rw [lt_iff_le_not_le]
      exact ⟨hB_nn, fun hle => hB0 (le_antisymm hle hB_nn)⟩
    let uy : F := dot u y
    have hres_nn : 0 ≤ sqNorm (vsub (smul B u) (smul uy y)) := sqNorm_nonneg _
    have hexp :
        sqNorm (vsub (smul B u) (smul uy y)) = B * (sqNorm u * B - uy * uy) := by
      unfold sqNorm dot vsub smul
      have h1 :
          (fun i : Fin d => (B * u i - uy * y i) * (B * u i - uy * y i)) =
          (fun i : Fin d =>
            ((B * B) * (u i * u i) - (2 * B * uy) * (u i * y i)) +
            (uy * uy) * (y i * y i)) := by
        funext i; grind
      rw [h1, finSum_add, finSum_sub, mul_finSum, mul_finSum, mul_finSum]
      have hB_def : finSum (fun i : Fin d => y i * y i) = B := rfl
      have huy_def : finSum (fun i : Fin d => u i * y i) = uy := rfl
      rw [hB_def, huy_def]
      grind
    rw [hexp] at hres_nn
    have hquot : 0 ≤ (B * (sqNorm u * B - uy * uy)) / B := div_nonneg hres_nn hB_pos
    have hB_ne : B ≠ 0 := pos_ne_zero hB_pos
    have hcancel : (B * (sqNorm u * B - uy * uy)) / B = sqNorm u * B - uy * uy := by grind
    rw [hcancel] at hquot
    exact le_of_sub_nonneg hquot

/--
**Theorem 1A (`platos_key_rms_norm_exact_vs_ls_shrinkage`)**:
Let `u = X R` (`‖u‖² > 0`) be the rotated centered donor states and `y = Y` (`‖y‖² > 0`) be
the centered recipient states (`maps.py:PlatosKey` vs. `TraceProcrustes`):
1. **Least-Squares Optimality of `s_trace`:** `s_trace = ⟨u, y⟩ / ‖u‖²` uniquely minimizes
   Euclidean MSE: `‖s u - y‖² = ‖s_trace u - y‖² + (s - s_trace)² ‖u‖²`;
2. **Regression-to-the-Mean Norm Shrinkage:** `‖s_trace u‖² ≤ ‖y‖²` universally, and whenever
   cross-model alignment is imperfect (`⟨u, y⟩² < ‖u‖² ‖y‖²`, i.e. `ρ² < 1`), **`‖s_trace u‖² < ‖y‖²`
   strictly**;
3. **Exact Energy Preservation of Plato's Key (`s_rms`):** Any RMS scale `s_rms` satisfying
   `s_rms² = ‖y‖² / ‖u‖²` (`Eq. 1`: `s_rms = ‖Y‖_F / ‖X‖_F`) preserves exact recipient norm
   `‖s_rms u‖² = ‖y‖²`!
-/
theorem platos_key_rms_norm_exact_vs_ls_shrinkage {d : Nat}
    (u y : Vec F d)
    (hu : 0 < sqNorm u)
    (s_rms : F) (hRms : s_rms * s_rms = sqNorm y / sqNorm u) :
    let s_trace : F := dot u y / sqNorm u
    (∀ s : F,
      sqNorm (vsub (smul s u) y) =
        sqNorm (vsub (smul s_trace u) y) + ((s - s_trace) * (s - s_trace)) * sqNorm u) ∧
    sqNorm (smul s_trace u) ≤ sqNorm y ∧
    (dot u y * dot u y < sqNorm u * sqNorm y → sqNorm (smul s_trace u) < sqNorm y) ∧
    sqNorm (smul s_rms u) = sqNorm y := by
  dsimp only
  let U : F := sqNorm u
  let Y : F := sqNorm y
  let uy : F := dot u y
  have hU_ne : U ≠ 0 := pos_ne_zero hu
  let s_trace : F := uy / U
  have hQuadExpand : ∀ r : F,
      sqNorm (vsub (smul r u) y) = (r * r) * U - 2 * r * uy + Y := by
    intro r
    unfold sqNorm dot vsub smul
    have h1 :
        (fun i : Fin d => (r * u i - y i) * (r * u i - y i)) =
        (fun i : Fin d => ((r * r) * (u i * u i) - (2 * r) * (u i * y i)) + y i * y i) := by
      funext i; grind
    rw [h1, finSum_add, finSum_sub, mul_finSum, mul_finSum]
    change (r * r) * U - (2 * r) * uy + Y = (r * r) * U - 2 * r * uy + Y
    grind
  have hMSE : ∀ s : F,
      sqNorm (vsub (smul s u) y) =
        sqNorm (vsub (smul s_trace u) y) + ((s - s_trace) * (s - s_trace)) * U := by
    intro s
    rw [hQuadExpand s, hQuadExpand s_trace]
    unfold s_trace
    grind
  have hTraceNorm : sqNorm (smul s_trace u) = (uy * uy) / U := by
    rw [sqNorm_smul]
    change ((uy / U) * (uy / U)) * U = (uy * uy) / U
    grind
  have hShrinkLe : sqNorm (smul s_trace u) ≤ Y := by
    rw [hTraceNorm]
    have hcs := cauchy_schwarz_sq u y
    have hdiv : 0 ≤ (U * Y - uy * uy) / U := div_nonneg (sub_nonneg_of_le hcs) hu
    have hrew : (U * Y - uy * uy) / U = Y - (uy * uy) / U := by grind
    rw [hrew] at hdiv
    exact le_of_sub_nonneg hdiv
  have hShrinkStrict : uy * uy < U * Y → sqNorm (smul s_trace u) < Y := by
    intro hStrict
    rw [hTraceNorm]
    have hdiv : 0 < (U * Y - uy * uy) / U := div_pos (sub_pos_of_lt hStrict) hu
    have hrew : (U * Y - uy * uy) / U = Y - (uy * uy) / U := by grind
    rw [hrew] at hdiv
    exact lt_of_sub_pos hdiv
  have hRmsNorm : sqNorm (smul s_rms u) = Y := by
    rw [sqNorm_smul, hRms]
    change (Y / U) * U = Y
    grind
  exact ⟨hMSE, hShrinkLe, hShrinkStrict, hRmsNorm⟩

/-- Two-candidate target Softmax probability `exp(z_target) / (exp(z_target) + exp(z_comp))`. -/
def binaryTargetProb (z_target z_comp : F) : F :=
  exp z_target / (exp z_target + exp z_comp)

/--
**Theorem 1B (`ls_shrinkage_inverts_argmax_and_starves_softmax`)**:
Why norm shrinkage degrades downstream Transformer generation (Table 4):
Suppose a norm-matched transferred state produces target logit `m_target` beating an unpatched
competitor/context logit `m_comp` (`0 < m_comp < m_target`), while least-squares shrinkage
attenuates the transferred state by factor `ρ` with `0 < ρ < m_comp / m_target`:
1. **Plato's Key (`s = 1`, norm-preserved)** wins greedy decoding (`m_comp < m_target`) with target
   probability strictly above `1 / 2` (`1 / 2 < binaryTargetProb m_target m_comp`);
2. **Least-Squares Shrinkage (`s = ρ`)** **inverts greedy `argmax`** (`ρ * m_target < m_comp`) and
   strictly starves target Softmax probability below `1 / 2`!
-/
theorem ls_shrinkage_inverts_argmax_and_starves_softmax
    (m_target m_comp rho : F)
    (hCompPos : 0 < m_comp)
    (hWin : m_comp < m_target)
    (hRhoUpper : rho < m_comp / m_target) :
    let z_shrunk : F := rho * m_target
    z_shrunk < m_comp ∧
    binaryTargetProb z_shrunk m_comp < (1 : F) / 2 ∧
    (1 : F) / 2 < binaryTargetProb m_target m_comp := by
  dsimp only
  have h2_pos : (0 : F) < 2 := ofNat_pos (by decide : 0 < 2)
  have h2_ne : (2 : F) ≠ 0 := pos_ne_zero h2_pos
  have hTargPos : 0 < m_target := lt_trans hCompPos hWin
  have hTargNe : m_target ≠ 0 := pos_ne_zero hTargPos
  have hFlip : rho * m_target < m_comp := by
    have hm := mul_lt_mul_of_pos_right hRhoUpper hTargPos
    have hr : (m_comp / m_target) * m_target = m_comp := by grind
    rw [hr] at hm
    exact hm
  -- Helper: `a < b → exp a / (exp a + exp b) < 1 / 2` and `b < a → 1 / 2 < exp a / (exp a + exp b)`
  have hHalfLt : ∀ {a b : F}, b < a → (1 : F) / 2 < binaryTargetProb a b := by
    intro a b hba
    unfold binaryTargetProb
    have hea : 0 < exp a := exp_pos a
    have heb : 0 < exp b := exp_pos b
    have hden : 0 < exp a + exp b := add_pos_of_pos_of_nonneg hea (le_of_lt heb)
    have hden_ne : exp a + exp b ≠ 0 := pos_ne_zero hden
    have hexp_lt : exp b < exp a := exp_strict_mono hba
    apply lt_of_sub_pos
    have hdiff :
        exp a / (exp a + exp b) - (1 : F) / 2 =
        (exp a - exp b) / (2 * (exp a + exp b)) := by grind
    rw [hdiff]
    exact div_pos (sub_pos_of_lt hexp_lt) (mul_pos h2_pos hden)
  have hLtHalf : ∀ {a b : F}, a < b → binaryTargetProb a b < (1 : F) / 2 := by
    intro a b hab
    unfold binaryTargetProb
    have hea : 0 < exp a := exp_pos a
    have heb : 0 < exp b := exp_pos b
    have hden : 0 < exp a + exp b := add_pos_of_pos_of_nonneg hea (le_of_lt heb)
    have hden_ne : exp a + exp b ≠ 0 := pos_ne_zero hden
    have hexp_lt : exp a < exp b := exp_strict_mono hab
    apply lt_of_sub_pos
    have hdiff :
        (1 : F) / 2 - exp a / (exp a + exp b) =
        (exp b - exp a) / (2 * (exp a + exp b)) := by grind
    rw [hdiff]
    exact div_pos (sub_pos_of_lt hexp_lt) (mul_pos h2_pos hden)
  exact ⟨hFlip, hLtHalf hFlip, hHalfLt hWin⟩


/-! ============================================================================
    PART II: MULTI-MODEL `GPAHub` LEAVE-ONE-OUT VARIANCE INVERSION,
             GAUSS–MARKOV CONSENSUS OPTIMALITY, & DARK-MEMORY RECOVERY
    ============================================================================ -/

/-- Expected leave-one-out squared residual of view `i` against the uniform mean of the
    other `M - 1` independent views with noise variances `v : Vec F M`:
    `d_i = v_i + (1 / (M - 1)²) ∑_{j ≠ i} v_j = v_i + (finSum v - v_i) / (M - 1)²`. -/
def expectedLooResidual {M : Nat} (v : Vec F M) : Vec F M :=
  let m1 : F := ofNatScalar (M - 1)
  fun i => v i + (finSum v - v i) / (m1 * m1)

/-- Closed-form leave-one-out variance inversion (`shared_space.py:estimate_loo_view_variances`). -/
def invertLooVariance {M : Nat} (d : Vec F M) : Vec F M :=
  let m : F := ofNatScalar M
  let m1 : F := ofNatScalar (M - 1)
  let m2 : F := ofNatScalar (M - 2)
  let baseline : F := finSum d / (m * m1)
  let prefactor : F := (m1 * m1) / (m * m2)
  fun i => prefactor * (d i - baseline)

/--
**Theorem 2A (`leave_one_out_variance_inversion_exact`)**:
For **every** multi-model hub of `M ≥ 3` models and **every** per-model noise-variance vector
`v : Vec F M`, `invertLooVariance (expectedLooResidual v) = v` **identically**!
-/
theorem leave_one_out_variance_inversion_exact {M : Nat} (hM : 3 ≤ M)
    (v : Vec F M) :
    invertLooVariance (expectedLooResidual v) = v := by
  have hm_pos : (0 : F) < ofNatScalar M := ofNat_pos (by omega : 0 < M)
  have hm1_pos : (0 : F) < ofNatScalar (M - 1) := ofNat_pos (by omega : 0 < M - 1)
  have hm2_pos : (0 : F) < ofNatScalar (M - 2) := ofNat_pos (by omega : 0 < M - 2)
  have hm_ne : (ofNatScalar M : F) ≠ 0 := pos_ne_zero hm_pos
  have hm1_ne : (ofNatScalar (M - 1) : F) ≠ 0 := pos_ne_zero hm1_pos
  have hm2_ne : (ofNatScalar (M - 2) : F) ≠ 0 := pos_ne_zero hm2_pos
  have hM_eq1 : (ofNatScalar M : F) = ofNatScalar (M - 1) + 1 := by
    have hs : M = (M - 1) + 1 := by omega
    conv => lhs; rw [hs]
    exact ofNatScalar_succ (M - 1)
  have hM1_eq2 : (ofNatScalar (M - 1) : F) = ofNatScalar (M - 2) + 1 := by
    have hs : M - 1 = (M - 2) + 1 := by omega
    conv => lhs; rw [hs]
    exact ofNatScalar_succ (M - 2)
  let m : F := ofNatScalar M
  let m1 : F := ofNatScalar (M - 1)
  let m2 : F := ofNatScalar (M - 2)
  let S : F := finSum v
  -- Compute `finSum (expectedLooResidual v) = (m / m1) * S`
  have hSumD : finSum (expectedLooResidual v) = (m / m1) * S := by
    unfold expectedLooResidual
    dsimp only
    have hPoint :
        (fun i : Fin M => v i + (S - v i) / (m1 * m1)) =
        (fun i : Fin M => ((m1 * m1 - 1) / (m1 * m1)) * v i + S / (m1 * m1)) := by
      funext i; grind
    change finSum (fun i : Fin M => v i + (S - v i) / (m1 * m1)) = (m / m1) * S
    rw [hPoint, finSum_add, mul_finSum, finSum_const]
    change ((m1 * m1 - 1) / (m1 * m1)) * S + m * (S / (m1 * m1)) = (m / m1) * S
    have hRel1 : m = m1 + 1 := hM_eq1
    grind
  funext i
  unfold invertLooVariance
  rw [hSumD]
  unfold expectedLooResidual
  change ((m1 * m1) / (m * m2)) *
      ((v i + (S - v i) / (m1 * m1)) - ((m / m1) * S) / (m * m1)) = v i
  have hRel1 : m = m1 + 1 := hM_eq1
  have hRel2 : m1 = m2 + 1 := hM1_eq2
  grind

/--
**Theorem 2B (`gauss_markov_precision_consensus_global_optimum`)**:
Exact Multi-Model Consensus Hub Variance Theorem (`GPAHub` in `shared_space.py`):
Given `M ≥ 2` aligned models with positive noise variances `0 < v m`, precision `τ_m = 1 / v m`,
total precision `P_tot = ∑_m τ_m`, and Gauss–Markov weights `w_opt m = τ_m / P_tot`:
1. `∑_m w_opt m = 1`;
2. **Exact Quadratic Variance Identity:** For *every* unbiased weight vector `w` (`∑_m w m = 1`),
   `∑_m (w m)² * v m = 1 / P_tot + ∑_m v m * (w m - w_opt m)²`;
3. **Consensus Beats Every Single Donor (`GPAHub` > Pairwise):** `1 / P_tot < v m` for **every**
   individual model `m : Fin M`;
4. **Precision Weighting Strictly Beats Uniform `1 / M` Averaging:** Whenever any two models have
   unequal noise variances (`v a ≠ v b`), `1 / P_tot < ∑_m (1 / M)² * v m` strictly!
-/
theorem gauss_markov_precision_consensus_global_optimum {M : Nat} (hM : 2 ≤ M)
    (v : Vec F M) (hv : ∀ m : Fin M, 0 < v m) :
    let tau : Vec F M := fun m => 1 / v m
    let P_tot : F := finSum tau
    let w_opt : Vec F M := fun m => tau m / P_tot
    let w_unif : Vec F M := fun _ => 1 / ofNatScalar M
    finSum w_opt = 1 ∧
    (∀ w : Vec F M, finSum w = 1 →
      finSum (fun m : Fin M => (w m * w m) * v m) =
        1 / P_tot + finSum (fun m : Fin M => v m * ((w m - w_opt m) * (w m - w_opt m)))) ∧
    (∀ m : Fin M, 1 / P_tot < v m) ∧
    (∀ a b : Fin M, v a ≠ v b →
      1 / P_tot < finSum (fun m : Fin M => (w_unif m * w_unif m) * v m)) := by
  dsimp only
  let tau : Vec F M := fun m => 1 / v m
  have hTauPos : ∀ m : Fin M, 0 < tau m := fun m => div_pos zero_lt_one (hv m)
  let m0 : Fin M := ⟨0, by omega⟩
  let P_tot : F := finSum tau
  have hP_pos : 0 < P_tot := finSum_pos_of_exists_pos (fun m => le_of_lt (hTauPos m)) (hTauPos m0)
  have hP_ne : P_tot ≠ 0 := pos_ne_zero hP_pos
  let w_opt : Vec F M := fun m => tau m / P_tot
  let w_unif : Vec F M := fun _ => 1 / ofNatScalar M
  -- 1. `finSum w_opt = 1`
  have hSumOpt : finSum w_opt = 1 := by
    unfold w_opt
    have hrew : (fun m : Fin M => tau m / P_tot) = (fun m : Fin M => tau m * (1 / P_tot)) := by
      funext m; grind
    rw [hrew, finSum_mul]
    change P_tot * (1 / P_tot) = 1
    grind
  -- 2. Exact quadratic decomposition
  have hDecomp : ∀ w : Vec F M, finSum w = 1 →
      finSum (fun m : Fin M => (w m * w m) * v m) =
        1 / P_tot + finSum (fun m : Fin M => v m * ((w m - w_opt m) * (w m - w_opt m))) := by
    intro w hw
    have hPoint :
        (fun m : Fin M => v m * ((w m - w_opt m) * (w m - w_opt m))) =
        (fun m : Fin M =>
          ((w m * w m) * v m - (2 / P_tot) * w m) + (1 / (P_tot * P_tot)) * tau m) := by
      funext m
      have hvm_ne : v m ≠ 0 := pos_ne_zero (hv m)
      unfold w_opt tau
      grind
    rw [hPoint, finSum_add, finSum_sub, mul_finSum, mul_finSum, hw]
    change finSum (fun m : Fin M => (w m * w m) * v m) =
      1 / P_tot + ((finSum (fun m : Fin M => (w m * w m) * v m) - (2 / P_tot) * 1) +
        (1 / (P_tot * P_tot)) * P_tot)
    grind
  -- 3. `1 / P_tot < v m` for every `m` when `M ≥ 2`
  have hBeatsSingle : ∀ m : Fin M, 1 / P_tot < v m := by
    intro m
    let other : Fin M := if m.val = 0 then ⟨1, by omega⟩ else ⟨0, by omega⟩
    have hne : m ≠ other := by
      unfold other
      by_cases hm0 : m.val = 0
      · simp only [hm0, ↓reduceIte]
        intro hEq
        have hv1 : m.val = 1 := congrArg Fin.val hEq
        omega
      · simp only [hm0, ↓reduceIte]
        intro hEq
        have hv0 : m.val = 0 := congrArg Fin.val hEq
        exact hm0 hv0
    have hTwo := two_entries_le_finSum (fun k => le_of_lt (hTauPos k)) hne
    have hStrictTau : tau m < P_tot := by
      have h1 := add_lt_add_left (tau m) (hTauPos other)
      rw [add_zero] at h1
      exact lt_of_lt_of_le h1 hTwo
    have hvm_pos : 0 < v m := hv m
    have hvm_ne : v m ≠ 0 := pos_ne_zero hvm_pos
    apply lt_of_sub_pos
    have hdiff : v m - 1 / P_tot = (v m / P_tot) * (P_tot - tau m) := by
      unfold tau; grind
    rw [hdiff]
    exact mul_pos (div_pos hvm_pos hP_pos) (sub_pos_of_lt hStrictTau)
  -- 4. Strictly beats uniform `1 / M` whenever `v a ≠ v b`
  refine ⟨hSumOpt, hDecomp, hBeatsSingle, ?_⟩
  intro a b hvNe
  have hM_pos : (0 : F) < ofNatScalar M := ofNat_pos (by omega : 0 < M)
  have hM_ne : (ofNatScalar M : F) ≠ 0 := pos_ne_zero hM_pos
  have hSumUnif : finSum w_unif = 1 := by
    unfold w_unif
    rw [finSum_const]
    grind
  rw [hDecomp w_unif hSumUnif]
  -- Show `w_unif a ≠ w_opt a ∨ w_unif b ≠ w_opt b`
  have hNotBothEq : ¬ (w_unif a = w_opt a ∧ w_unif b = w_opt b) := by
    rintro ⟨haEq, hbEq⟩
    have hSameUnif : w_unif a = w_unif b := rfl
    have hOptEq : w_opt a = w_opt b := by rw [← haEq, ← hbEq]
    unfold w_opt tau at hOptEq
    have hva_ne : v a ≠ 0 := pos_ne_zero (hv a)
    have hvb_ne : v b ≠ 0 := pos_ne_zero (hv b)
    exact hvNe (by grind)
  have hExistsPos : ∃ k : Fin M,
      0 < v k * ((w_unif k - w_opt k) * (w_unif k - w_opt k)) := by
    by_cases ha : w_unif a = w_opt a
    · have hb : w_unif b ≠ w_opt b := fun hb => hNotBothEq ⟨ha, hb⟩
      have hdiff_ne : w_unif b - w_opt b ≠ 0 := fun hz => hb (by grind)
      exact ⟨b, mul_pos (hv b) (sq_pos_of_ne_zero hdiff_ne)⟩
    · have hdiff_ne : w_unif a - w_opt a ≠ 0 := fun hz => ha (by grind)
      exact ⟨a, mul_pos (hv a) (sq_pos_of_ne_zero hdiff_ne)⟩
  rcases hExistsPos with ⟨k, hkPos⟩
  have hRemPos :
      0 < finSum (fun m : Fin M => v m * ((w_unif m - w_opt m) * (w_unif m - w_opt m))) :=
    finSum_pos_of_exists_pos
      (fun m => mul_nonneg (le_of_lt (hv m)) (sq_nonneg _))
      hkPos
  have hAdd := add_lt_add_left (1 / P_tot) hRemPos
  rw [add_zero] at hAdd
  exact hAdd

/--
**Theorem 2C (`multi_donor_consensus_recovers_dark_memory`)**:
Zero-Shot Dark-Memory Threshold Recovery (`dark_memories.py`, Section 4.3):
Suppose Recipient Model B encodes a factual readout `u_fact` with decoding threshold `τ_decode`:
- The latent Platonic representation `z_star` lies above threshold (`τ_decode < ⟨u_fact, z_star⟩`,
  so the fact is genuinely stored in B's weights),
- Yet B's native zero-shot hidden state `z_self` misses (`⟨u_fact, z_self⟩ < τ_decode`),
- While `M` aligned donors (`z_m = z_star + ε_m`) are pooled with unbiased weights `∑_m w_m = 1`
  whose pooled directional noise satisfies `|∑_m w_m ⟨u_fact, ε_m⟩| < ⟨u_fact, z_star⟩ - τ_decode`.

Then the pooled hub state `z_pool = ∑_m w_m z_m` strictly crosses `τ_decode`
(`τ_decode < ⟨u_fact, z_pool⟩`), eliciting B's dark memory without modifying B's weights!
-/
theorem multi_donor_consensus_recovers_dark_memory {M d : Nat}
    (u_fact z_star z_self : Vec F d)
    (eps : Fin M → Vec F d)
    (w : Vec F M) (hw : finSum w = 1)
    (tau_decode : F)
    (_hStored : tau_decode < dot u_fact z_star)
    (_hNativeMiss : dot u_fact z_self < tau_decode)
    (hDenoised :
      absVal (finSum (fun m : Fin M => w m * dot u_fact (eps m))) <
        dot u_fact z_star - tau_decode) :
    let z_pool : Vec F d := fun i => finSum (fun m : Fin M => w m * (z_star i + eps m i))
    dot u_fact z_self < tau_decode ∧ tau_decode < dot u_fact z_pool := by
  dsimp only
  let z_pool : Vec F d := fun i => finSum (fun m : Fin M => w m * (z_star i + eps m i))
  -- Expand `dot u_fact z_pool = dot u_fact z_star + ∑_m w_m ⟨u_fact, ε_m⟩`
  have hPoolDot :
      dot u_fact z_pool =
        dot u_fact z_star + finSum (fun m : Fin M => w m * dot u_fact (eps m)) := by
    have hSplit :
        z_pool = vadd z_star (fun i => finSum (fun m : Fin M => w m * eps m i)) := by
      funext i
      unfold z_pool vadd
      have hp : (fun m : Fin M => w m * (z_star i + eps m i)) =
          (fun m : Fin M => w m * z_star i + w m * eps m i) := by
        funext m; grind
      rw [hp, finSum_add, finSum_mul, hw, one_mul]
    rw [hSplit]
    unfold dot vadd
    have hd :
        (fun i : Fin d => u_fact i * (z_star i + finSum (fun m : Fin M => w m * eps m i))) =
        (fun i : Fin d => u_fact i * z_star i +
          finSum (fun m : Fin M => u_fact i * (w m * eps m i))) := by
      funext i
      rw [left_distrib, ← mul_finSum]
    rw [hd, finSum_add]
    have hSwap :
        ∀ {r c : Nat} (g : Fin r → Fin c → F),
          finSum (fun i : Fin r => finSum (fun m : Fin c => g i m)) =
          finSum (fun m : Fin c => finSum (fun i : Fin r => g i m)) := by
      intro r c g
      induction r with
      | zero =>
        simp only [finSum]
        exact (finSum_zero c).symm
      | succ r ih =>
        simp only [finSum, ih (fun i m => g i.castSucc m), ← finSum_add]
    rw [hSwap (fun i m => u_fact i * (w m * eps m i))]
    have hFactor :
        (fun m : Fin M => finSum (fun i : Fin d => u_fact i * (w m * eps m i))) =
        (fun m : Fin M => w m * finSum (fun i : Fin d => u_fact i * eps m i)) := by
      funext m
      rw [← mul_finSum]
      exact finSum_congr (fun i => by grind)
    rw [hFactor]
  let err : F := finSum (fun m : Fin M => w m * dot u_fact (eps m))
  have hNegErrLt : -err < dot u_fact z_star - tau_decode := by
    change absVal err < dot u_fact z_star - tau_decode at hDenoised
    unfold absVal at hDenoised
    by_cases he : 0 ≤ err
    · rw [ite_eq_left he] at hDenoised
      have hneg_le : -err ≤ err := by
        have h1 : -err ≤ 0 := by
          have h := add_le_add_right (-err) he
          rw [zero_add, add_right_neg] at h
          exact h
        exact le_trans h1 he
      exact lt_of_le_of_lt hneg_le hDenoised
    · rw [ite_eq_right he] at hDenoised
      exact hDenoised
  refine ⟨_hNativeMiss, ?_⟩
  rw [hPoolDot]
  apply lt_of_sub_pos
  have hrew : (dot u_fact z_star + err) - tau_decode =
      (dot u_fact z_star - tau_decode) - (-err) := by grind
  rw [hrew]
  exact sub_pos_of_lt hNegErrLt


/-! ============================================================================
    PART III: SCHUR HARMONIC NON-INTERTWINABILITY OF POST-RoPE KV CACHES VS.
              POSITION-FREE RESIDUAL-STREAM ALIGNMENT
    ============================================================================ -/

/-- `2 × 2` planar Rotary Position Embedding matrix `[[c, -s], [s, c]]`. -/
def rot2D (c s : F) : Mat F 2 2 :=
  fun i j =>
    if i.val = 0 then (if j.val = 0 then c else -s)
    else (if j.val = 0 then s else c)

private theorem fin2_cases_pk (i : Fin 2) : i = ⟨0, by decide⟩ ∨ i = ⟨1, by decide⟩ := by
  rcases i with ⟨val, isLt⟩
  have h : val = 0 ∨ val = 1 := by omega
  rcases h with rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr rfl

private theorem finSum2_pk (f : Fin 2 → F) :
    finSum f = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ := by
  simp only [finSum]
  have h0 : (Fin.castSucc (Fin.last 0) : Fin 2) = ⟨0, by decide⟩ := rfl
  have h1 : (Fin.last 1 : Fin 2) = ⟨1, by decide⟩ := rfl
  rw [h0, h1, zero_add]

/--
**Theorem 3A (`schur_post_rope_kv_intertwiner_trivial`)**:
**Schur's Lemma for Heterogeneous Rotary Position Embeddings:**
Let `R_A = rot2D c_A s_A` and `R_B = rot2D c_B s_B` be 2D rotary matrices at any token position `p`
where Donor Model A and Recipient Model B have distinct rotary cosines `c_A ≠ c_B` (for example,
at `p = 1` across rotary bases `θ = 10^4`, `5×10^5`, and `10^6`).
Then a position-independent linear KV-cache translator `T : Mat F 2 2` intertwines `R_A` and `R_B`
(`T R_A = R_B T`) **if and only if `T = 0` (`∀ i j, T i j = 0`)**!
-/
theorem schur_post_rope_kv_intertwiner_trivial
    (c_A s_A c_B s_B : F)
    (hcNe : c_A ≠ c_B)
    (T : Mat F 2 2) :
    matMul T (rot2D c_A s_A) = matMul (rot2D c_B s_B) T ↔
    (∀ i j : Fin 2, T i j = 0) := by
  let i0 : Fin 2 := ⟨0, by decide⟩
  let i1 : Fin 2 := ⟨1, by decide⟩
  have h2_pos : (0 : F) < 2 := ofNat_pos (by decide : 0 < 2)
  have h2_ne : (2 : F) ≠ 0 := pos_ne_zero h2_pos
  constructor
  · intro hInter
    have h00 := congrFun (congrFun hInter i0) i0
    have h01 := congrFun (congrFun hInter i0) i1
    have h10 := congrFun (congrFun hInter i1) i0
    have h11 := congrFun (congrFun hInter i1) i1
    simp only [matMul, finSum2_pk, rot2D, i0, i1, ↓reduceIte] at h00 h01 h10 h11
    let t00 := T i0 i0
    let t01 := T i0 i1
    let t10 := T i1 i0
    let t11 := T i1 i1
    let dc : F := c_A - c_B
    let ds_minus : F := s_A - s_B
    let ds_plus : F := s_A + s_B
    have hdc_pos : 0 < dc * dc := sq_pos_of_ne_zero (fun hz => hcNe (by grind))
    have hDetMinus_pos : 0 < dc * dc + ds_minus * ds_minus :=
      add_pos_of_pos_of_nonneg hdc_pos (sq_nonneg ds_minus)
    have hDetPlus_pos : 0 < dc * dc + ds_plus * ds_plus :=
      add_pos_of_pos_of_nonneg hdc_pos (sq_nonneg ds_plus)
    have hDetMinus_ne : dc * dc + ds_minus * ds_minus ≠ 0 := pos_ne_zero hDetMinus_pos
    have hDetPlus_ne : dc * dc + ds_plus * ds_plus ≠ 0 := pos_ne_zero hDetPlus_pos
    let v1 : F := t00 + t11
    let v2 : F := t01 - t10
    let u1 : F := t00 - t11
    let u2 : F := t01 + t10
    have hvEq1 : v1 * dc + v2 * ds_minus = 0 := by
      unfold v1 v2 dc ds_minus t00 t01 t10 t11
      grind
    have hvEq2 : -(v1 * ds_minus) + v2 * dc = 0 := by
      unfold v1 v2 dc ds_minus t00 t01 t10 t11
      grind
    have hv1_zero : v1 = 0 := by
      have h : v1 * (dc * dc + ds_minus * ds_minus) =
          (v1 * dc + v2 * ds_minus) * dc - (-(v1 * ds_minus) + v2 * dc) * ds_minus := by grind
      rw [hvEq1, hvEq2] at h
      grind
    have hv2_zero : v2 = 0 := by
      have h : v2 * (dc * dc + ds_minus * ds_minus) =
          (v1 * dc + v2 * ds_minus) * ds_minus + (-(v1 * ds_minus) + v2 * dc) * dc := by grind
      rw [hvEq1, hvEq2] at h
      grind
    have huEq1 : u1 * dc + u2 * ds_plus = 0 := by
      unfold u1 u2 dc ds_plus t00 t01 t10 t11
      grind
    have huEq2 : -(u1 * ds_plus) + u2 * dc = 0 := by
      unfold u1 u2 dc ds_plus t00 t01 t10 t11
      grind
    have hu1_zero : u1 = 0 := by
      have h : u1 * (dc * dc + ds_plus * ds_plus) =
          (u1 * dc + u2 * ds_plus) * dc - (-(u1 * ds_plus) + u2 * dc) * ds_plus := by grind
      rw [huEq1, huEq2] at h
      grind
    have hu2_zero : u2 = 0 := by
      have h : u2 * (dc * dc + ds_plus * ds_plus) =
          (u1 * dc + u2 * ds_plus) * ds_plus + (-(u1 * ds_plus) + u2 * dc) * dc := by grind
      rw [huEq1, huEq2] at h
      grind
    have ht00 : T i0 i0 = 0 := by
      change t00 = 0
      have h : 2 * t00 = v1 + u1 := by unfold v1 u1; grind
      rw [hv1_zero, hu1_zero] at h
      grind
    have ht11 : T i1 i1 = 0 := by
      change t11 = 0
      have h : 2 * t11 = v1 - u1 := by unfold v1 u1; grind
      rw [hv1_zero, hu1_zero] at h
      grind
    have ht01 : T i0 i1 = 0 := by
      change t01 = 0
      have h : 2 * t01 = u2 + v2 := by unfold u2 v2; grind
      rw [hu2_zero, hv2_zero] at h
      grind
    have ht10 : T i1 i0 = 0 := by
      change t10 = 0
      have h : 2 * t10 = u2 - v2 := by unfold u2 v2; grind
      rw [hu2_zero, hv2_zero] at h
      grind
    intro r c
    rcases fin2_cases_pk r with rfl | rfl <;> rcases fin2_cases_pk c with rfl | rfl
    · exact ht00
    · exact ht01
    · exact ht10
    · exact ht11
  · intro hZero
    funext i j
    simp only [matMul, finSum2_pk, hZero]
    grind

/-- Plato's Key residual-stream affine map `ẑ_B(z) = μ_B + s · R(z - μ_A)` (Eq. 1). -/
def platosKeyTransform {d : Nat}
    (mu_A mu_B : Vec F d) (s : F) (R : Mat F d d) (z_A : Vec F d) : Vec F d :=
  vadd mu_B (smul s (matVec R (vsub z_A mu_A)))

/--
**Theorem 3B (`residual_stream_platos_key_position_invariant`)**:
Unlike post-RoPE KV-cache vectors (Theorem 3A), pre-attention residual-stream hidden states
(`site="resid"`, `PlatosKey` Eq. 1) carry no position-dependent rotary factor: for every orthogonal
alignment `R` (`IsOrthogonal R`), `platosKeyTransform` maps `μ_A ↦ μ_B` exactly and preserves
every centered pairwise inner product up to uniform scale `s²` across all sequence positions!
-/
theorem residual_stream_platos_key_position_invariant {d : Nat}
    (mu_A mu_B : Vec F d) (s : F) (R : Mat F d d) (hR : IsOrthogonal R) :
    (∀ z1 z2 : Vec F d,
      dot (vsub (platosKeyTransform mu_A mu_B s R z1) mu_B)
          (vsub (platosKeyTransform mu_A mu_B s R z2) mu_B) =
        (s * s) * dot (vsub z1 mu_A) (vsub z2 mu_A)) ∧
    (∀ z : Vec F d,
      sqNorm (vsub (platosKeyTransform mu_A mu_B s R z) mu_B) =
        (s * s) * sqNorm (vsub z mu_A)) := by
  have hCancelMean : ∀ z : Vec F d,
      vsub (platosKeyTransform mu_A mu_B s R z) mu_B =
        smul s (matVec R (vsub z mu_A)) := by
    intro z
    funext i
    unfold platosKeyTransform vsub vadd
    grind
  have hDot : ∀ z1 z2 : Vec F d,
      dot (vsub (platosKeyTransform mu_A mu_B s R z1) mu_B)
          (vsub (platosKeyTransform mu_A mu_B s R z2) mu_B) =
        (s * s) * dot (vsub z1 mu_A) (vsub z2 mu_A) := by
    intro z1 z2
    rw [hCancelMean z1, hCancelMean z2]
    let u1 := matVec R (vsub z1 mu_A)
    let u2 := matVec R (vsub z2 mu_A)
    have hSmulDot : dot (smul s u1) (smul s u2) = (s * s) * dot u1 u2 := by
      unfold dot smul
      have hp : (fun i : Fin d => (s * u1 i) * (s * u2 i)) =
          (fun i : Fin d => (s * s) * (u1 i * u2 i)) := by
        funext i; grind
      rw [hp, mul_finSum]
    rw [hSmulDot]
    unfold u1 u2
    rw [hR (vsub z1 mu_A) (vsub z2 mu_A)]
  refine ⟨hDot, ?_⟩
  intro z
  exact hDot z z

end LinearAlgebra

end PlatosKeyFormal
