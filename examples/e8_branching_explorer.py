"""Explore maximal subalgebras and competing branching paths from E8."""

import anyalgebra.branching as ab
import anyalgebra.weights as aw

E8 = aw.lie_type("E8")
explorer = ab.explore(E8)

print("ONE-STEP CATALOG")
print(explorer.tree(max_depth=1))

print("\nEVERY MAXIMAL A1 PATH AND THE ADJOINT BRANCHING")
print(explorer.show_paths("A1", E8.highest_root(), max_steps=1))

print("\nONE DELIBERATE CHOICE")
chosen = explorer.path("A1", max_steps=1, index=1)
print(chosen.diagram())
print(chosen.show(E8.highest_root()))

print("\nDO THE PATHS AGREE AT THE ENDPOINT?")
print(explorer.compare(E8.highest_root(), "A1", max_steps=1).show())

print("\nWHICH COMPLEX MAXIMAL EMBEDDINGS HAVE E8(-24) REAL FORMS?")
print(explorer.real_form("E8(-24)").show(include_incompatible=True))
