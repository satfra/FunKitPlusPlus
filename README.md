# FunKit++

A C++ engine for deriving functional equations in QFT, which takes functional derivatives of a master equation (e.g. the Wetterich flow), expands the result over a field-content truncation, and merges equivalent diagrams — the Mathematica-free counterpart of [FunKit](https://github.com/satfra/FunKit).

## Building & running

Clone the repo, build and install:
```sh
git clone https://github.com/satfra/FunKitPlusPlus.git
mkdir -p FunKitPlusPlus/build
cd FunKitPlusPlus/build
cmake ..
make -j 16                                          # adjust to your number of CPUs
make install
```
The default install location is `$HOME/.local/`. To run the test suite, use `ctest`:
```sh
ctest                                               # run the test suite
```
After opening a new console, you can directly use `funkit`:
```sh
funkit <input.{toml,json}>                        # run the pipeline on an input file
funkit <input.{toml,json}> --only ZA3,ZAcbc       # write only these kernels
funkit --print-basis <basis files>                # print the elements of basis files, as parsed
funkit --help                                     # list the options
funkit --version                                  # print version, kernel backends, directory of the data files
```

For each `[[equation]]` of the file, the executable takes the derivatives,
truncates and simplifies. An equation with contractions goes on to momentum
routing and the diagrammatic rules. Results are printed, or written to the
directories given in `[output]` and [`[flows]`](#kernels-for-diffrg).

`--only` takes the names of [kernels](#a-c-kernel) and derives only the equations they need.
The name of an equation stands for the equation and the kernels that need no other one,
unless a kernel has this name. The files of other kernels stay as they are, and the library in `[flows]` has all
kernels of the input that have been written so far.

## Input files & syntax

Inputs are TOML or JSON files with the same structure, chosen by the file extension. This is a
short overview; all keys are described in the [documentation]. For working
examples, see `examples/`.

### A flow equation

The flow of the two-point function of a scalar theory, `phi.toml`:

```toml
[[fields.commuting]]
name = "phi"

[[equation]]
name       = "phi2"
terms      = "FDOp[phi[x]] FDOp[phi[y]] Wetterich"   # two derivatives of the Wetterich equation
symmetries = [ { exchange = [ "x", "y" ] } ]         # merge diagrams that differ by x <-> y

[truncation]                                         # the fields each object may have
Rdot       = [ [ "phi", "phi" ] ]
Propagator = [ [ "phi", "phi" ] ]
GammaN     = [ [ "phi", "phi", "phi" ], [ "phi", "phi", "phi", "phi" ] ]
```

`funkit phi.toml` prints the polarisation diagram and the tadpole (shortened here):

```
phi2 = FEq[
  FTerm[1,    Propagator[...], GammaN[{phi,phi,phi},...], Propagator[...], GammaN[{phi,phi,phi},...], Propagator[...], Rdot[...]],
  FTerm[-1/2, Propagator[...], GammaN[{phi,phi,phi,phi},...], Propagator[...], Rdot[...]]
 ]
```

To write the result to files, add `[output]` with a `dir` and `formats = ["wl", "json"]`.

### A C++ kernel

With the momenta of the legs, a contraction and a rule for each object, FunKit computes the
diagrams and writes them as a C++ function. Append this to `phi.toml`:

```toml
[equation.legs]                          # the momenta of the external legs
x = { momentum = "p" }
y = { momentum = "-p" }

[[equation.contract]]                    # what to contract the result with
name = "one"
expr = "1"

[[equation.kernel]]
name      = "phi2"
contracts = [ "one" ]
backend   = "form"
frame     = "propagator"                 # p and the loop momentum in components, shipped with FunKit
arguments = [ "k", "m2", "g", "lambda", "RB", "RBdot" ]

[symbols]
parameters = [ "k", "m2", "g", "lambda" ]

[output]
dir = "out"                              # relative to the input file

[[rule]]                                 # the propagator
object = "Propagator"
fields = [ "phi", "phi" ]
legs   = [ { momentum = "p1" }, { momentum = "p2" } ]
expr   = "1/(sp[p1, p1] + m2 + RB[k^2, sp[p1, p1]])"
[[rule]]                                 # the derivative of the regulator
object = "Rdot"
fields = [ "phi", "phi" ]
legs   = [ { momentum = "p1" }, { momentum = "p2" } ]
expr   = "RBdot[k^2, sp[p1, p1]]"
[[rule]]                                 # the vertices, here constant
object = "GammaN"
fields = [ "phi", "phi", "phi" ]
legs   = [ { momentum = "p1" }, { momentum = "p2" }, { momentum = "p3" } ]
expr   = "g"
[[rule]]
object = "GammaN"
fields = [ "phi", "phi", "phi", "phi" ]
legs   = [ { momentum = "p1" }, { momentum = "p2" }, { momentum = "p3" }, { momentum = "p4" } ]
expr   = "lambda"
```

This needs [FORM](https://github.com/form-dev/form). `out/phi2.hh` then has the integrand of
the loop integral, without the integration measure. It needs only the standard library:

```cpp
class phi2_kernel
{
public:
  static auto kernel(const double L, const double cosL, const double P, const double k, const double m2, const double g,
      const double lambda, const auto &RB, const auto &RBdot);
```

The arguments are the variables of the frame, here `L`, `cosL` and `P`, and then `arguments` in the
order written. The regulator functions `RB` and `RBdot` are called with `k^2` and the squared
momentum of the line.

For theories with spin or gauge groups, rules and contractions can use the tensor bases shipped
in `share/bases`, e.g. `basis = "AA"` in a rule and `projector = "AA"` in a contraction. The
backend `"numtracer"` needs a build with NumTracer, four dimensions and SU(N) groups with a
number for N.

### Notation

- `Type[field[index], ...]` is an object such as `Propagator`, `GammaN` or `Rdot`. An index stands
  for the momentum and all indices of the field, and a minus sign makes it a lower index.
- An index that appears twice in a term is summed over; one that appears once is an external leg.
- `FDOp[phi[x]]` is the functional derivative with respect to `phi`, with the external leg `x`.
- `AnyField` stands for any field of the theory. The truncation expands it.
- Pairs of fields are written as (antifield, field), e.g. `pair = ["psibar", "psi"]`. Ghosts need
  `statistics = "Bose"`.
- Numbers are exact: `0.1` is 1/10.
- These master equations are built in, with G = `Propagator`, Γ = `GammaN`, R = `R`, Ṙ = `Rdot`
  and φ̇ = `Phidot`. The indices a, b, c run over all fields:

  | name | stands for |
  | ---- | ---------- |
  | `Wetterich` | ½ G^{ab} Ṙ_{ab} |
  | `GeneralizedFlow` | −φ̇^a Γ_a + ½ G^{ab} Ṙ_{ab} + G^{ab} φ̇_b^c R_{ac} |
  | `RGInvGeneralizedFlow` | −φ̇^a Γ_a + ½ G^{ab} Ṙ_{ab} |
  | `DSE[A[x]]` | the Dyson–Schwinger equation of the field `A` |

### Top-level keys

Only `equation` is required. Unknown keys are an error.

| key | meaning |
| --- | ------- |
| `equation` | the equations to derive, with their contractions and kernels |
| `kernel` | kernels with contractions of several equations |
| `fields` | the fields: `commuting`, `grassmann`, and sources |
| `spacetime`, `groups` | dimensions and heat bath; groups such as colour = SU(Nc) |
| `truncation` | the fields each type of object may have |
| `rule` | what an object stands for: tensors and dressings |
| `objects` | further types of objects |
| `symbols`, `macros` | parameters and functions in expressions; shorthands |
| `basis`, `basis_groups` | tensor bases, and which groups of the theory they refer to |
| `frame` | the components of the momenta in a kernel |
| `search_paths` | extra folders with bases and frames |
| `kernel_defaults`, `argument_lists`, `cpp_types` | settings that kernels share |
| `flows`, `diffrg_settings` | the DiFfRG library to write, and how it integrates |
| `output`, `form`, `run` | output files, how to run FORM, run options |
| `include` | other input files to merge into this one |

### What is not checked

These mistakes give wrong or incomplete results without an error:

- `symmetries` that do not hold for the contraction and for the momenta of the frame. For example,
  three gluons may be exchanged at the symmetric point, but not at momenta of different length.
- A type of object that is missing in `[truncation]` may carry all fields.
- With `GammaN = "rules"` in `[truncation]`, diagrams with a vertex that has no rule are left out.
  The run prints which vertices it uses.
- A rule that `when` restricts to some momenta, if its dressing depends on the order of equal legs.

### Kernels for DiFfRG

FunKit can also write a CMake library with integrators for [DiFfRG](https://github.com/satfra/DiFfRG).
In the example above, replace `arguments` in the kernel by

```toml
arguments = [ { names = [ "k", "m2", "g", "lambda" ], type = "double" } ]

[equation.kernel.diffrg]
integrator  = "Integrator_p2_1ang"
coordinates = [ "LogarithmicCoordinates1D<double>" ]
regulator   = "DiFfRG::PolynomialExpRegulator<>"     # provides RB and RBdot
execution   = "GPU"                                  # or "TBB", "Threads"
number      = "double"                               # or "float"

[flows]
name = "ScalarFlows"
dir  = "flows"
```

The application needs `add_subdirectory(flows)` in its `CMakeLists.txt`, after
`find_package(DiFfRG REQUIRED)`, and links to `ScalarFlows`:

```cpp
#include "flows/flows.hh"

ScalarFlows flows(config);                              // a DiFfRG::ConfigTree
flows.set_k(k);
flows.phi2.map(result, coordinates, k, m2, g, lambda);  // result[i] at coordinates.forward(i)
flows.phi2.get(value, P, k, m2, g, lambda);             // at one P
```

<!-- TODO: replace by the URL of the documentation once it is online -->
[documentation]: #
