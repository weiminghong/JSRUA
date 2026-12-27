import Std
namespace Guard
/- Contract of an AUTO-CONTINUATION, never a physical success certificate.
   This rule may only spend the remainder of a request made by the controller. -/
structure Evidence where
  fresh : Bool
  live : Bool
  clean : Bool
  fixed : Bool
  carried : Bool
  closer : Bool
  towardGoal : Bool
  stableGrip : Bool
  clear : Bool
  deriving Repr

def allow (e : Evidence) : Bool :=
  e.fresh && e.live && e.clean && e.clear &&
    ((e.fixed && !e.carried && e.closer) ||
     (!e.fixed && e.carried && e.stableGrip && e.towardGoal))

theorem prerequisites (e : Evidence) (ok : allow e = true) :
  e.fresh = true ∧ e.live = true ∧ e.clean = true ∧ e.clear = true := by
  simp only [allow, Bool.and_eq_true] at ok
  exact ⟨ok.1.1.1.1, ok.1.1.1.2, ok.1.1.2, ok.1.2⟩
theorem noUnsupportedCarry (e : Evidence) (ok : allow e = true) (h : e.carried = true) :
  e.fixed = false ∧ e.stableGrip = true ∧ e.towardGoal = true := by
  simp [allow, h] at ok
  exact ⟨ok.2.1.1, ok.2.1.2, ok.2.2⟩
theorem noBlindRepeat (e : Evidence) (ok : allow e = true) (no : e.carried = false) :
  e.fixed = true ∧ e.closer = true := by
  simp [allow, no] at ok
  exact ok.2
def decode (n : Nat) : Evidence :=
  ⟨n.testBit 0, n.testBit 1, n.testBit 2, n.testBit 3, n.testBit 4,
   n.testBit 5, n.testBit 6, n.testBit 7, n.testBit 8⟩
def table := ((List.range 512).filter (fun n => allow (decode n)))
end Guard
def main : IO Unit := IO.println (repr Guard.table)
