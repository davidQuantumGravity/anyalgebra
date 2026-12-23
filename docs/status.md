# AnyAlgebra current status

**Measurement baseline:** 2026-08-30

**Development note updated:** 2026-11-02
**Authoritative for:** current implementation, verification, and distribution status

## Later releases

The tags `v0.1.8`, `v0.1.9` and
`v0.1.10` were made on 2026-10-10. Together they add the convenience layer,
the family modules, the interface work, Lie structure theory, and
representations with branching, on top of the milestone below. Version
0.1.11, released on 2026-12-22, completes the exceptional complex
maximal-subalgebra catalog, adds interactive branching-path exploration, generates the infinite
classical square and form-tensor families, and reproduces the abnormal special
irreducible catalog through ambient rank fifteen. It also adds complete
real-form compatibility rows for compact E8, E8(8), and E8(-24), plus compact
target generation for other simple sources. Version 0.1.12 makes exact
multiplication, elimination, Lie, representation and census computations do
less repeated work, with the same exact results. Version 0.1.13 closes five
gaps for Lie algebras: recognition in any basis, Levi decomposition and
comparison, explicit matrices with invariant tensors, real forms with their
embeddings, and representations of `E8` with more than a hundred million
dimensions. The [changelog](../CHANGELOG.md) lists the changes. From `0.1.11` on, each version
tag is also published on PyPI (`python -m pip install anyalgebra`).

Package versions name what can be installed, and the
[README](../README.md#version-numbers) states what each kind of release
promises. Research milestones are named separately, `R1`, `R2`, and so on,
and are not package versions.

Everything below this section is the record of the 0.1.0 checkpoint and is
kept as it was measured then.

## Summary

AnyAlgebra is a **locally complete 0.1.0 source milestone**. All 60 sequential
v0.1 tasks have been implemented, reviewed, and accepted. `V01-060` passed all
eight aggregate gates. This is a local source-milestone claim, not a Git tag,
published distribution, or broad research-completion claim.

The v0.1 candidate implements the bounded `NEW-01` finite nonassociative-algebra
census and fingerprint-atlas slice. It also adds exact generic multilinear
evaluation and composition-algebra controls used to test that machinery. This
is an engineering and bounded-computation claim, not a general classification
of finite algebras or completion of the broader exceptional-physics program.

The figures in this table are the frozen record of that checkpoint, measured
on the maintainer's complete working tree. This repository leaves out internal
process records and research modules that are not published yet, so a checkout
of it runs a smaller selection: on 2026-10-05 its neutral suite ran about
2,330 tests at 96 percent combined statement and branch coverage, and the
tests that audit internal records skipped with an explicit reason.

| Status dimension | Current state | Evidence or meaning |
|---|---|---|
| Source version at the checkpoint | `0.1.0` | `src/anyalgebra/_version.py` then; version `0.1.13` now |
| Closed source scope | 60 of 60 v0.1 tasks accepted | `V01-060` passed the aggregate readiness gate |
| Historical v0.0.1 coverage | 14,578/14,578 statements and 4,960/4,960 branches | Frozen 60-file historical ledger remains valid |
| Current standalone full suite | **2,807 passed, 2 skipped** in 647.05 seconds | Run with AlgMul and research paths deliberately set to nonexistent locations; skips are Windows symlink capability controls |
| Final v0.1 neutral suite | **2,421 passed, 2 skipped, 302 deselected** from 2,423 selected tests | The two skips are Windows symlink-creation controls; the separate legacy and licensed-backend lane is excluded |
| Coverage-instrumented suite | **2,392 passed, 2 skipped, 302 deselected** in 485.54 seconds | The frozen V01-056 run owns the measured coverage artifact |
| v0.1 source coverage | 20,320/21,093 statements (96.3353 percent), 6,529/7,052 branches (92.5837 percent), 95.3953 percent combined | `build/coverage-v01-final.json`, SHA-256 `FDBDD25FC998294B25B8DAEA685ACC5EE7215D8843F1B1367562E7BCC621E3C6` |
| Current static checks | Ruff passed across 361 files; strict MyPy passed across 313 package/test files and 33 example files | Rechecked after standalone-fixture migration |
| Traceability | 7 features, 7 actions, 6 stories, 12 tests, 5 components, and 8 APIs; zero findings | `V01-060` passed the final traceability and readiness checks |
| Reference corpus | 19,683 raw order-three binary tables; 729 commutative tables; 129 certified relabeling orbits | Complete only under the checked-in bounds and equivalence policy |
| Reference atlas | 862 built and verified objects | Includes 129 representatives, 12 associative, 7 idempotent, and 15 unique-identity matches |
| Atlas semantic hash | `sha256:245384be017e38895d684456272eddb5e81a2974220debf348f41e17561eb843` | Reproduced independently from the wheel and source archive |
| Candidate wheel | `anyalgebra-0.1.0-py3-none-any.whl`, 104 members, SHA-256 `13BCCFBA78F50EE3AE70B893EA5E57BE7F03B2FC54B70680BB02096692092484` | Temporary local artifact inspected and clean-installed |
| Candidate source archive | `anyalgebra-0.1.0.tar.gz`, 626 members, SHA-256 `9083FB88F2C6647EB241F2A6D6A1076B29DBCE5BB45B7D6FDFA4265F91045DAE` | Temporary local artifact inspected and clean-installed |
| Legacy AlgMul lane | **301 passed** with 2,508 non-legacy tests deselected | Uses committed receipts and synthetic inputs; no external AlgMul or research checkout is read |
| Git release at the checkpoint | **No Git tag; not tagged** | The 0.1.0 candidate was never tagged; the first tag is `v0.1.8` |
| Publication | **Not published; publication is not claimed** | No package-index upload was attempted or verified |
| Research completion | Not claimed | `NEW-01` is a bounded computational dossier; experimental exceptional modules are not promoted to the v0.1 stable surface |

## What the candidate can do

The implemented v0.1 surface can:

- evaluate arbitrary-arity multilinear operations on exact sparse elements
  while enforcing literal-parent, operation, coercion, and expression-order
  rules;
- specify bounded finite-carrier censuses with declarative constraints,
  relabeling policies, deterministic ordering, and explicit resource ceilings;
- enumerate reference operation tables, prune by symmetry, construct canonical
  labels, and return checked isomorphism or bounded nonisomorphism outcomes;
- compute capability-aware law, unit, subobject, ideal, derivation, span, and
  fingerprint records where the subject and bounds support them;
- build, load, validate, query, and replay a versioned deterministic atlas; and
- exercise exact quaternion, split-quaternion, octonion, and split-octonion
  fixtures as finite-basis controls, including composition, alternativity,
  Moufang, isotropy, zero-divisor, idempotent, center, nucleus, derivation, and
  basis-invariance checks.

The public contracts and executable walkthrough are in
[the v0.1 API](api/api-v0.1.md) and
[the census manual](guides/finite-algebra-census.md).

## Evidence boundaries

The following claims are deliberately separate:

- **source version** is the value exported by the checked-out package source;
- **milestone complete** means every bounded task and final acceptance gate has
  passed;
- **artifact verified** means a wheel and source archive were built, inspected,
  and clean-installed locally;
- **tagged** means a corresponding Git tag exists and was inspected;
- **published** means the distribution was verified on its intended package
  index; and
- **research complete** applies only to an explicitly bounded project dossier
  with reproducible evidence.

At this checkpoint the source is 0.1.0, both candidate artifact formats are
verified, and the bounded local source milestone is complete. It is not tagged,
not published, and does not establish a broad mathematical or physical result.

## Experimental exceptional work

Modules under `anyalgebra.experimental` remain outside the stable v0.1 API.
They include bounded Albert/F4, magic-square, BCH, and related
exact-certificate experiments. Their exact checks do not by themselves prove
general construction theorems or a physics model. Stable API promotion still
requires a separate contract, independent identification gates, and explicit
claim scope.

The external `AlgMul.wl` working source is 194,003 bytes with SHA-256
`2752CF4A6146E97CAE0EB093725641F9A03D9AF2410D30CBBA7721594C60F98E`.
The historical audit pins a different 194,012-byte source. The 36 legacy
failures preserve that mismatch as evidence; they are not neutral v0.1 product
failures and are not silently redefined as parity.

## Reproduce the candidate checks

From the repository root, with the development dependencies installed:

```powershell
python -m pytest -q -m "not legacy and not optional_backend"
python tools/check_v0_1_artifacts.py .
python tools/reproduce_v0_1_atlas.py .
```

The artifact and reproduction tools build temporary isolated environments.
They do not tag Git, retain a signed release bundle, or publish a distribution.
The reproduction tool reports the atlas semantic hash recorded in the table
above.

Two further gates read the maintainer's internal process records and run only
in a maintainer checkout:

```powershell
python tools/audit_v0_1_traceability.py --no-execute
python tools/validate_project_contract.py .
```
