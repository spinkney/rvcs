# rvcs

A local version-control and behavioral-evidence store for asking which parts of a program determine its observable output. A revision can carry reversible Gödel numbers for source, conditional independence measurements for instrumented code sites, and a two-sided anytime-valid audit for candidate simplifications. A separate symbolic backend verifies pure multi-function Python modules returning `bool`, `int`, or `str` literals across their full Boolean input domain.

## What it is for

`rvcs` sits alongside an existing Git repository as a verification and simplification harness, connecting empirical site tracing, exact decision-diagram proofs, and sequential statistical testing in one loop:

- **Locating redundant internal computations before editing.** `trace python` and `trace compile` resolve named code snippets or line numbers to SHA-256-pinned byte spans and aggregate observed runs into a finite trace law. `filtration` measures each site's conditional Doob energy given the remaining sites; zero last-reveal energy identifies branches or intermediate values that carry no additional information about the outcome on that workload.
- **Proving equivalence and flag retirement for Python rule modules.** Routing, authorization, and feature-flag policies often factor logic across helpers and return action strings or integer status codes. `analyze` and `diff --function` inline non-recursive helpers in the same file, represent each return literal by its guard decision diagram, test all $2^d$ Boolean flag combinations without running Python, produce a concrete counterexample input whenever two commits disagree, and compute the exact minimum Bayes error $1-E_X[\max_y P(Y=y\mid X)]$ of dropping a flag under Bernoulli weights or a logged call histogram.
- **Gating automated or multi-language code simplifications.** For compiled or arbitrary-language repositories where exhaustive symbolic verification is unavailable, `import-git` snapshots `main` and any number of candidate refactor branches into `.rvcs/store.db`. `plan` freezes all $K$ candidates under a family error budget $\alpha$, fingerprints the host toolchain, and optionally declares a once-per-tree `build` command. `audit --until-decided --jobs M` evaluates pre-committed seeds in parallel copy-on-write sandboxes, stopping broken edits early on the rejecting boundary ($p>\varepsilon$) and certifying surviving edits on the accepting boundary ($p<\varepsilon$). `proposal --patch` emits a unified diff ready for `git apply`.

Its boundaries follow directly from those two models. `.rvcs/store.db` is a local evidence database with whole-file merges and no network transport, rather than a Git hosting replacement. Sequential audits certify risk relative to the registered input sampler and observer, so behaviors outside the sampler's support are invisible to black-box trials. Symbolic verification covers loop-free, side-effect-free Python over Boolean entry parameters (up to 128 inputs and 50,000 diagram nodes).

## End-to-end Git workflow

The script below creates a small Git repository with a baseline routing policy and two candidate simplification branches (`cand-valid` and `cand-buggy`), imports them into a separate `audit-store` directory so the Git working tree stays clean during inspection, runs all three checks, and applies the certified patch back to Git. It requires `rvcs`, `git`, and `python3` on `PATH`.

```sh
mkdir git-demo
cd git-demo
git init -b main
git config user.email "demo@example.com"
git config user.name "Demo"

cat > router.py <<'EOF'
def xor_mask(bit: bool, mask: bool) -> bool:
    return bit ^ mask


def route(urgent: bool, vip: bool, signed: bool, noise: bool) -> str:
    masked_u = xor_mask(urgent, mask=noise)
    masked_v = xor_mask(vip, mask=noise)
    same_tier = masked_u == masked_v
    audit_crumb = urgent ^ noise
    if not signed:
        return "hold"
    if urgent and vip:
        return "expedite"
    if same_tier and audit_crumb:
        return "standard"
    return "standard"
EOF

cat > run.py <<'EOF'
import sys
from router import route

bits = int(sys.stdin.readline(), 16)
print(route(bool(bits & 1), bool(bits & 2), bool(bits & 4), bool(bits & 8)))
EOF

git add router.py run.py
git commit -m "Baseline router"

git checkout -b cand-valid
cat > router.py <<'EOF'
def route(urgent: bool, vip: bool, signed: bool, noise: bool) -> str:
    if not signed:
        return "hold"
    return "expedite" if (urgent and vip) else "standard"
EOF
git commit -am "Remove dead masking and helper"

git checkout main
git checkout -b cand-buggy
cat > router.py <<'EOF'
def route(urgent: bool, vip: bool, signed: bool, noise: bool) -> str:
    if not signed:
        return "hold"
    return "expedite" if (urgent or vip) else "standard"
EOF
git commit -am "Over-broad expedite rule"
git checkout main
cd ..

mkdir audit-store
cd audit-store
rvcs init
rvcs import-git main --repo ../git-demo
rvcs branch cand-valid main
rvcs import-git cand-valid --branch cand-valid --repo ../git-demo
rvcs branch cand-buggy main
rvcs import-git cand-buggy --branch cand-buggy --repo ../git-demo

# 1. Trace internal sites and measure conditional Doob energies
cat > trace_spec.json <<'EOF'
{
  "function": "router.py::route",
  "boolean_domain": true,
  "sites": [
    { "name": "signed_guard", "path": "router.py", "match": "not signed" },
    { "name": "vip_gate", "path": "router.py", "match": "urgent and vip" },
    { "name": "same_tier", "path": "router.py", "line": 8 },
    { "name": "audit_crumb", "path": "router.py", "line": 9 }
  ]
}
EOF
rvcs trace python main trace_spec.json -o traces.json
rvcs commit -m "Pin trace table" traces.json
rvcs filtration main traces.json

# 2. Prove exact equivalence and witness the broken branch symbolically
rvcs analyze main router.py::route
rvcs diff main cand-valid --function router.py::route
rvcs diff main cand-buggy --function router.py::route

# 3. Run the black-box sequential audit across both candidates with early stopping
cat > contract.json <<'EOF'
{
  "runner": ["python3", "run.py"],
  "epsilon": "1/10",
  "alpha": "1/20",
  "mixture": "dyadic",
  "revision_edits": [
    { "name": "cand-valid", "revision": "cand-valid", "paths": ["router.py"] },
    { "name": "cand-buggy", "revision": "cand-buggy", "paths": ["router.py"] }
  ]
}
EOF
rvcs commit -m "Register simplification contract" contract.json
plan=$(rvcs plan main contract.json --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["evidence_id"])')
rvcs audit "$plan" 1 --to 200 --until-decided
rvcs audit "$plan" 2 --to 200 --until-decided

# 4. Apply the certified candidate back onto the Git working tree
rvcs proposal "$plan" 1 --patch | git -C ../git-demo apply
git -C ../git-demo diff router.py
```

In step 1, `filtration` reports `Residual variance 0` after `signed_guard` and `vip_gate`; both `same_tier` and `audit_crumb` score `0` ordered energy and `0` energy given all other sites despite varying across the workload (`overlap mass` `7/8` and `1`). In step 2, `analyze` marks `noise` removable across all 16 Boolean assignments and shrinks the body from 41 syntax nodes to 15; `diff --function` proves `cand-valid` equivalent on every assignment and catches `cand-buggy` changing `"standard"` to `"expedite"` on probability mass `1/4` (witness `{"noise": false, "signed": true, "urgent": false, "vip": true}`). In step 3, `audit --until-decided` certifies `cand-valid` as `"risk below tolerance under the registered law"` at trial 41 and halts `cand-buggy` early as `"risk above tolerance under the registered law"` with a replayable witness seed. Step 4 applies the `cand-valid` diff cleanly onto `../git-demo`.

## Run the language-independent audit

With `rvcs` installed on your `PATH`, the following runs a mixed Python and JavaScript program from the project root. This example needs Python 3 and Node.js on macOS or Linux. The generic auditor invokes only the toolchain named by your project.

```sh
mkdir martingale-demo
cp examples/polyglot/main.py examples/polyglot/policy.js examples/polyglot/contract.json martingale-demo/
cd martingale-demo
rvcs init
rvcs commit -m "Register policy and observer" main.py policy.js contract.json
plan=$(rvcs plan main contract.json --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["evidence_id"])')
rvcs profile "$plan"
rvcs audit "$plan" 1 --to 45
rvcs audit "$plan" 2 --to 45
rvcs replay "$plan" 2 00000000000000000000000000000002
rvcs proposal "$plan" 1
```

Both edits delete a duplicated line. Dropping the second Python `abs` saves 21 bytes. Dropping the second JavaScript bit flip saves 10 bytes and reverses the returned flag on every case. Both edits preserve the marginal output histogram on the eight discovery tapes. After revealing the tape, their code energies are respectively 0 and 1/2. The validation example uses risk tolerance 1/10 and a 1/20 family error budget for two candidates. The first edit crosses its threshold on the 41st agreeing trial. The second produces replayable differences.

The companion [mathematical note](martingale-audit.pdf) gives the coding construction, the distribution-valued Doob martingale, the edit-energy identity and the sequential risk guarantee.

For an observed byte string $Y$, write $\Phi(Y)=e_{G(Y)}$ for its unit vector. Along an increasing family of observations $\mathcal F_j$, the process $M_j=E[\Phi(Y)\mid\mathcal F_j]$ gives the conditional law of the output. For a retained context $\mathcal G$ and additional code-site value $Z$,

$$
S(Z\mid\mathcal G)=E\big\|E[\Phi(Y)\mid\mathcal G,Z]-E[\Phi(Y)\mid\mathcal G]\big\|_2^2.
$$

The squared displacement is zero exactly when $Y\perp Z\mid\mathcal G$. For a fair selector $A$ choosing between two code trees and a common complete execution tape $U$, the result specializes to $S(A\mid U)=\tfrac12 P\{O(P,U)\ne O(Q,U)\}$. The first prediction averages two unit vectors. Revealing the selector moves it halfway to one of them. Distinct outcomes have squared distance two.

The validation martingale runs across fresh trials. It tests excessive risk $p\ge\varepsilon$ with a mixture of Bernoulli likelihood ratios for alternatives $q=0$ and $q=\varepsilon/2$. Under the null the conditional expected multiplier is at most one. Hence the probability that the evidence ever reaches $1/\alpha_e$ is at most $\alpha_e$. The CLI uses $\alpha_e=\alpha/K$ for $K$ registered alternatives and downward-rounded capital arithmetic. [Waudby-Smith and Ramdas, *Estimating means of bounded random variables by betting*](https://arxiv.org/abs/2010.09686)

The two alternatives leave a blind interval. The $q=\varepsilon/2$ component grows only while the loss rate stays below $\ln r/(\ln 2+\ln r)$ with $r=(1-\varepsilon/2)/(1-\varepsilon)$, which is about $0.72\,\varepsilon$ for small $\varepsilon$, and the $q=0$ component ends at the first loss. A true risk between that rate and $\varepsilon$ satisfies the contract, yet its stream can cross only by early luck, and the chance of that does not approach one as trials accumulate. With $\varepsilon=1/10$, $\alpha_e=1/40$ and true risk $0.08$, the stream stays inconclusive with probability $0.71$. A contract can set `"mixture": "dyadic"` to use the alternatives $q_k=\varepsilon(1-2^{-k})$ for $k=0,\dots,12$ with capital shares $2^{-(k+1)}$, the last one taking the remainder. Every component is a likelihood ratio against an alternative below $\varepsilon$, so the mixture is a test supermartingale with the same bound. This is diversified Kelly betting in the terms of the paper above. Some component grows at every true risk below $0.9998\,\varepsilon$, and at risk $0.08$ in the same setting the median stream crosses after 1,884 trials. Half the capital stays on $q=0$, so the all-agreement stream of the example still crosses at trial 41. The spread costs roughly 10 to 25 percent more trials at the median when the true risk is between $0.2\,\varepsilon$ and $0.6\,\varepsilon$. The plan records the registered mixture. A contract that names none keeps the two-point mixture and the plan ID it had.

Alongside the accepting process, `audit` runs a symmetric rejecting supermartingale for the null $p\le\varepsilon$, mixing the alternatives $q_k=\varepsilon+(1-\varepsilon)2^{-k}$ for $k=0,\dots,32$ with shares $2^{-(k+1)}$ and the remainder on the last. Half of that capital sits on $q_0=1$, so consecutive early failures reject rapidly while deeper components detect slight excess risk above $\varepsilon$. Both processes stop updating at the first trial $\tau$ where either reaches $1/\alpha_e$; on an agreement every rejecting multiplier is below one and on a loss every accepting multiplier is below one, so the two crossings are mutually exclusive and optional stopping preserves the $\alpha_e$ false-decision bound on each side.

### Number a codebase

`number REV` emits a reversible hexadecimal natural number for the complete tracked tree. `number REV PATH --span START:END` numbers a half-open byte interval. It also accepts a candidate tree ID from a registered plan. `decode` reads a numeral on standard input and returns a lossless JSON manifest. For instance, `rvcs number main | rvcs decode` recovers every path, executable flag and file byte. Large tree numerals are as information-rich as the tree itself. Reports use a compact object reference whenever the full numeral can be regenerated.

### Measure existing instrumentation

`filtration REV TABLE` reads a committed finite trace law. In `examples/sites`, initialize a new rvcs repository, commit `routing.c` and `traces.json`, then run `rvcs filtration main traces.json`. The table identifies source files by SHA-256 of their raw bytes, gives each named code site a byte range, and records ordered site values, an outcome, an optional context, and a positive integer count per row. Imported monitors can supply categorical values, numbers, nested JSON, or hex strings for arbitrary bytes. Decimal values are compared exactly, with numerical normalization. Source fingerprints protect against applying an old table to changed source. The instrument supplying the table determines its provenance and coverage.

The command reports the increment along the declared reveal order, the increment when each site is revealed last, the remaining outcome variance, and the workload mass on which that site actually varies conditional on all the others. Zero last-reveal energy means conditional independence on the supplied table. Perfectly aliased sites can both score zero individually. A concrete combined deletion needs its own experiment.

To construct a pinned table without counting UTF-8 byte offsets or computing source digests by hand, `trace compile REV SPEC_JSON [--observations PATH] [-o OUT]` resolves each site against the committed files in `REV` from a unique `"match"` substring, a 1-based `"line"` or `"lines": [start, end]` span, or explicit `"start"` and `"end"` offsets, and aggregates raw JSON or JSONL observations keyed either positionally (`"values"`) or by site name (`"sites"`). For Python modules, `trace python REV SPEC_JSON [-o OUT]` instruments the declared sites with Python's `ast` module inside a temporary checkout, executes a target `"function"` (across `"boolean_domain": true` or supplied `"cases"` / `"cases_path"`) or a committed `"driver"` script, distinguishes reached values from unreached branches, and writes the resulting `traces.json` pinned to the original committed source bytes.

### Audit a concrete rewrite

`plan REV CONTRACT` freezes the original tree, alternative trees, observer, sampling rule, executable fingerprints, tolerated mismatch rate and candidate family. It does not modify a source file. `scan_duplicates` proposes removal of a repeated adjacent nonblank line in the specified files. Supply language-specific transformations as entries in `edits` with `name`, `path`, a unique UTF-8 `match` or byte `start` and `end`, and `replacement` or `replacement_hex`. Omitting replacement means deletion. Each registered candidate saves bytes relative to the same baseline. For a multi-file transformation, use a `revision_edits` entry with `name`, `revision` and `paths`. It copies the specified additions, changes and deletions from that revision into one candidate and measures the net byte saving. Identical resulting trees share one candidate slot. Use `export CANDIDATE_TREE NEW_DIR` to materialize a full alternative, or `proposal PLAN EDIT --patch` to emit a unified diff suitable for `git apply`.

The `runner` is an executable argument array. It receives case bytes on stdin and emits the observable bytes on stdout with exit status zero. An optional `build` command runs once in each staged tree before trials begin, so compiled projects build once per version and `runner` can invoke the resulting binary directly. With no `sampler`, stdin is a 32-character hexadecimal random tape followed by a newline. An optional `sampler` command runs once per seed in the original tree and maps that tape to the exact input bytes given to both implementations. Include any required common randomness in those bytes. `track_tools` adds external executables to the fingerprint record. Register the environment that supplies transitive dependencies and shared services. Each invocation receives a fresh copy-on-write clone (or recursive copy) of the staged tree and an ordinary local process environment. A host tool is fingerprinted by the file its name resolves to and executed through the path it was found at, so an interpreter reached through a virtual environment keeps that environment. `timeout_seconds` bounds a whole observation. The adapter must exit and its output must end within it. Every adapter runs in a session of its own, and anything it leaves running in its process group is killed when the observation ends.

`profile` executes both versions on the committed discovery tapes. It computes exact statistics on that finite table and produces a witness whenever a measured output changes. `audit --to N` acquires fresh uniform 128-bit tapes and advances one persistent stream to at least `N` trials; adding `--until-decided` treats `N` as a ceiling and stops as soon as acceptance or rejection crosses $1/\alpha_e$. Both `profile` and `audit` accept `--jobs M` to evaluate paired cases in parallel batches while pre-committing reserved seeds in SQLite and folding observations in trial order. Pending tapes are reused after interruption. Concurrent requests serialize for each candidate. Retries and `replay` do not double count. Adapter or build failures and timeouts count as conservative losses in validation. Discovery failures produce an incomplete profile. Repeating a check after threshold crossing keeps collecting differences.

The default error budget covers any stopping time and selection among candidates within that particular frozen plan. Further registrations require their own allocation for a repository-wide error guarantee. A probabilistic pass supports a positive workload tolerance. The symbolic backend below supplies pointwise equivalence within its supported fragment.

## Run the exact Boolean example

The symbolic backend parses the committed Python file directly without a Python runtime. From the repository root, run the following in a fresh demo directory.

```sh
mkdir demo
cd demo
cp ../examples/policy.py policy.py
cp ../examples/paired_calls.json paired_calls.json
rvcs init
rvcs commit -m "Original policy and sample workload" policy.py paired_calls.json
rvcs analyze main policy.py::same_bucket
rvcs analyze main policy.py::same_bucket --workload paired_calls.json
rvcs analyze main policy.py::release

cp ../examples/policy_v2.py policy.py
rvcs commit -m "Simplify the comparison and allow expedited release" policy.py
rvcs diff main~1 main --function policy.py::same_bucket
rvcs diff main~1 main --function policy.py::release
rvcs diff main~1 main --function policy.py::release --prob expedited=1/100
```

The first analysis proposes `return left == right`. In the original, `encoded_left = left ^ mask` and `encoded_right = right ^ mask`. Both intermediate values change when the mask flips. Their equality is invariant. Under independent fair bits, all three inputs are marginally independent of the return. Only the mask can be eliminated.

| Input | Marginally independent | Independent given the other inputs | Probability that flipping it changes the result | Smallest error after dropping it |
| --- | --- | --- | ---: | ---: |
| `left` | Yes | No | 1 | 1/2 |
| `right` | Yes | No | 1 | 1/2 |
| `mask` | Yes | Yes | 0 | 0 |

The supplied joint workload contains 100 calls in which `left` and `right` always agree. On that workload the function always returns true. All three inputs pass the conditional independence test. On the admitted Boolean domain, only `mask` is removable. The report includes fixed inputs exposing the dependence on `left` and `right` even though the workload never exercised a mismatch.

The `same_bucket` diff reports equal returns for every assignment. The `release` diff finds an actual change when `approved=True`, `signed=False` and `expedited=True`. Its probability is $1/8$ for fair inputs and $1/400$ when expedited release has probability $1/100$ and the other two inputs remain independent and fair.

## The algebra

Let $\Omega=\{0,1\}^d$, the set of admitted inputs. A deterministic function body denotes a random variable $Y=f(X,Z)$ on this space. Here $Z$ is one input under review and $X$ contains all the others. Real-valued functions on $\Omega$ form an algebra under pointwise addition and multiplication. Boolean events are its idempotents, $B^2=B$. A conditional expression with guard $B$ and arms $U,V$ denotes $BU+(1-B)V$.

Set $f_0(x)=f(x,0)$ and $f_1(x)=f(x,1)$. Then $f=f_0+Z(f_1-f_0)$. The symbolic removal criterion is $f_0=f_1$ on every admitted $x$. If this holds, $f_0$ provides an explicit representative that reads only $X$. Otherwise an $x$ for which the two outputs differ gives a counterexample to every $Z$-free implementation on the full domain.

Equip the inputs with a product Bernoulli law and write $p=P(Z=1)$ and $J_Z=P_X(f_0(X)\ne f_1(X))$. The program computes all probabilities with rational arithmetic.

| Quantity | Exact value | Interpretation |
| --- | --- | --- |
| $\operatorname{Cov}(Y,Z)$ | $p(1-p)E_X[f_1-f_0]$ | Zero is equivalent to marginal independence for these binary variables. Effects of opposite sign can cancel. |
| $E[\operatorname{Var}(Y\mid X)]$ | $p(1-p)J_Z$ | Zero is equivalent to $Y\perp Z\mid X$ for this deterministic observable under the declared law. |
| $I(Y;Z\mid X)$ in bits | $h_2(p)J_Z$ | In a pivotal context, $Y$ equals $Z$ or its complement. In all other contexts $Y$ is constant. |
| $\min_g P\{Y\ne g(X)\}$ | $\min(p,1-p)J_Z$ | Smallest achievable error among all Boolean functions of the retained inputs. |

Here $h_2$ denotes binary entropy. The minimum-error expression follows by choosing the more probable output separately at each $x$. When $f_0=f_1$, that choice makes no error. When they differ, the two possible outputs have probabilities $p$ and $1-p$. The report exposes the pivot probability, the minimum error, the independence decisions and a concrete witness for every structurally essential input.

For a correlated workload let $p_x=P(Z=1\mid X=x)$ and $D(x)=\mathbf{1}\{f_0(x)\ne f_1(x)\}$. The residual variance becomes $E[p_X(1-p_X)D(X)]$, and the minimum classification error becomes $E[\min(p_X,1-p_X)D(X)]$. The joint-law implementation groups input counts by the retained context and computes both quantities directly. A histogram describes exactly its specified finite law. A population error estimate from logged calls would additionally require a sampling model.

With positive probability on every input tuple, conditional independence also gives the pointwise removal criterion. The CLI accepts zero weights as well. For example, setting `--prob expedited=0` makes the release diff have zero probability while it still returns the assignment on which the two revisions disagree. Every proposed rewrite must pass the pointwise comparison, including on zero-mass inputs. The same Boolean influence can be expressed as the probability that changing a coordinate changes the output. [O'Donnell, *Analysis of Boolean Functions*, section 2.2](https://www.cs.cmu.edu/~odonnell/papers/Analysis-of-Boolean-Functions-by-Ryan-ODonnell.pdf)

## How the analysis works

The front end parses the committed file and symbolically evaluates a selected function in a reduced ordered binary decision diagram. The parameter order fixes the variable order. Equal cofactors collapse to one node. A traversal of the XOR of two roots supplies an input on which they differ. Weighted model counting gives the probability of that event. This compares the two revisions on the same input assignment, which distinguishes programs that happen to have identical output distributions. [Bryant, *Graph-Based Algorithms for Boolean Function Manipulation*](https://doi.org/10.1109/TC.1986.1676819)

The rewrite search considers original subexpressions over the essential inputs and a Python expression reconstructed from the reduced diagram. It reparses each candidate and compares its diagram with the original. To qualify, a candidate must contain fewer expression and statement nodes. The search is heuristic about expression size. The equivalence check covers every Boolean assignment. A suggestion replaces the executable body and preserves the function's call signature.

The observer is the homogeneous return value (`bool`, `int` or `str`) for built-in Boolean entry arguments. Pure Boolean functions emit the `rvcs/boolean-return/v1` report; integer- and string-returning functions represent each reachable outcome by its guard diagram and emit `rvcs/categorical-return/v1` with exact rational `output_distribution` weights and minimum categorical drop error $1-E_X[\max_y P(Y=y\mid X)]$. The accepted module consists of plain, undecorated function definitions and an optional docstring. Functions can call non-recursive helper functions defined in the same module (with positional or keyword arguments) and use local assignments, `bool`/`int`/`str` literals, unary `+`/`-` on integers, `not`, `and`, `or`, `&`, `|`, `^`, `==`, `!=`, conditional expressions, returning `if/else` blocks and returning guard clauses. The selected function and any called helper must return on every path. Names are compared in the NFKC form that Python gives identifiers, and reports use that form. Imports, external or recursive calls, loops, mutations and external effects fall outside this model. The analyzer reads committed bytes without executing project code. It reports an error if syntax falls outside the fragment or the diagram exceeds its budget. The prototype caps inputs at 128 and unique nonterminal nodes at 50,000. Decision diagrams can grow exponentially for an unfavorable function or variable order. [Bryant, 1986](https://doi.org/10.1109/TC.1986.1676819)

## Working with history

The repository is a single local SQLite database. SHA-256 identifies typed objects for file bytes, trees, commits and evidence. Evidence records name the committed blob and revision, observed function, input order, analysis model, probabilities and findings. Repeating an analysis on the same commit with the same probabilities yields the same evidence ID. Evidence can be added to a past revision without changing its commit ID.

| Command | Effect |
| --- | --- |
| `init` | Initialize a repository in the current directory. |
| `commit -m MSG [--branch NAME] FILE...` | Add or update explicit repository-relative regular files. Other entries inherit the parent snapshot. `--remove PATH` records a deletion. |
| `import-git [GIT_REV] [--branch NAME] [--repo DIR]` | Import a Git commit snapshot directly into an rvcs branch (`--skip-unsupported` omits symlinks and submodules). |
| `branch NAME [REV]` | Create a branch at a commit. Writes target `main` by default. |
| `merge REV [--into NAME]` | Fast-forward or record a two-parent, three-way file merge. For conflicts, supply each reviewed working path with `--resolve PATH`. A resolved path that no longer has a file records a deletion. |
| `status [--branch NAME]` | Compare tracked working files with a branch. |
| `log [REV]` | Show first-parent history, including second-parent IDs at merges. |
| `show REV PATH` | Write the exact historical bytes to standard output. |
| `export REV NEW_DIR` | Restore a complete tree of regular files and executable bits into a fresh directory. |
| `diff OLD NEW` | List added, modified and deleted paths. |
| `analyze REV PATH::NAME [--json]` | Test each input for independence, measure the cost of dropping it and propose a verified shorter return when one is found. |
| `diff OLD NEW --function PATH::NAME [--json]` | Compare Boolean or categorical (`int`/`str`) return values, report the exact changed probability and exhibit a concrete changed input. |
| `trace compile` / `trace python` | Resolve site anchors or instrument a committed Python workload to emit a SHA-256-pinned `traces.json` table for `filtration`. |
| `proposal PLAN EDIT [--path PATH] [--patch]` | Emit the candidate file bytes, multi-file manifest, or a `git apply`-compatible unified diff. |
| `reports [REV]` or `evidence ID` | List evidence attached to a commit or display the recorded JSON. |

Revision arguments accept a branch, a commit ID, an unambiguous ID prefix of at least eight hex digits, or first-parent expressions such as `main~2`. `HEAD` refers to `main`. Analysis and function diffs accept repeated `--prob NAME=P` flags. Unspecified inputs use $1/2$. Alternatively, `--workload PATH` reads a committed JSON histogram with ordered `inputs` and integer `counts` keyed by bit strings. A diff uses the workload from its newer argument (`NEW`). Evidence records identify the precise workload blob. Merges advance the selected branch atomically. Use `export` to materialize its tree. The current version covers local repositories and whole-file three-way merges. It requires a single best merge base and has no network transport.

## Extending the observable

For finite enums, the same removal proof compares every pair of cofactors at fixed retained inputs. Under an arbitrary joint input law the best achievable categorical error is $1-E_X[\max_y P(Y=y\mid X)]$. For square-integrable numeric output and squared loss, the best predictor after deleting $Z$ is $E[Y\mid X]$ and its error is $E[\operatorname{Var}(Y\mid X)]$. These criteria quantify what the retained inputs can recover. Constructing a short executable expression for that predictor is a separate synthesis problem. [Beiglböck and Yuan, *Advanced Probability Theory*, theorem 4.9](https://www.mat.univie.ac.at/~mathias/Advanced_Probability.pdf#page=49)

For stateful programs, the revision contract must specify the observations callers can distinguish, such as a return or exception, writes and ordered external events. For randomized programs, comparing old and new runs with a shared random tape measures pathwise equivalence. Comparing their output laws answers a different question. Recorded workloads can rank candidate simplifications under their observed distribution. An equality check over admitted executions or a workload-specific error bound determines which claim the evidence supports.

## Build and check the implementation

From the project root, install the release binary with `cargo install --path .` and run the test suite with `cargo test`. The suite compares the symbolic results with independent truth-table calculations for **all 256 Boolean functions of three inputs**, checks synthesized expressions for equivalence across all assignments and exercises the CLI on fresh repositories. It includes a 64-input parity function, degenerate workload probabilities, immutable evidence, concurrent commits, rollback, merges and binary export.
