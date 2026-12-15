# Notebooks

Short, runnable tours of what AnyAlgebra can do. Each notebook explains its
calculations in plain language and is stored with its outputs, so it can be
read on GitHub without running anything. To run one, open it in Google Colab
with its badge, or locally in Jupyter after installing the package.

| Notebook | What it shows | Run time |
|---|---|---|
| [01 Quaternions, octonions and the Fano plane](01_octonions.ipynb) | exact octonion arithmetic, a nonassociative triple, the Fano plane read off the table, identities proved for every element | a few seconds |
| [02 Your own structure](02_your_own_structure.ipynb) | algebras from a typed table, a Lie algebra recognised as `su(2)` or `sl(2,R)`, a Jordan algebra, finite operations, counting semigroups | a few seconds |
| [03 Which Lie algebra is this?](03_which_lie_algebra.ipynb) | roots, Cartan matrices and real forms from structure constants; `sl(2,O) = so(9,1)` and `su(3,O) = f4` | about 30 seconds |
| [04 Representations of E6](04_e6_branching.ipynb) | weights, tensor products, the cubic invariant, the centre, branching to every maximal subalgebra | a few seconds |
| [05 A chain to the Standard Model](05_chain_to_the_standard_model.ipynb) | `E6 > SO(10) > SU(5) > SU(3) x SU(2) x U(1)`, hypercharge, the charges of one family, `sin^2 theta_W = 3/8` | a few seconds |

On Colab the first code cell installs the package from GitHub; anywhere else
it does nothing. Locally, install the package from a clone as described in
the [main README](../README.md#install), then start Jupyter in this folder.

Every notebook is also run by `tests/docs/test_notebooks.py`, which executes
the code cells without Jupyter and checks that each cell still prints the
stored output.
