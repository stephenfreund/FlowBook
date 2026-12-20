# Edits to the paper and supplement (FIX_PLAN 6.8, 6.9)

These edits are written from `FlowBookSupplementalMaterialsProof.pdf` (in this repository) and the paper PDF.
The LaTeX sources are not in this repository, so the math below is plain LaTeX without the paper's macros.
Line numbers refer to the PDFs.

## 1. Supplement, Fig. 8 [Std-Insert]

As written, the rule overwrites position _i_ (`C' = C[i := c]`, `O' = O[i := ⊥]`), when it should insert a new
cell there. Replace the two premises with:

```latex
C' = C_{1..i-1},\, c,\, C_{i..n} \qquad O' = O_{1..i-1},\, \bot,\, O_{i..n}
```

Extend the notation sentence at lines 73–75 to:

> …and $X[i := v]$ to denote the sequence $X$ with position $i$ updated to $v$. We write
> $X_{1..i-1}, v, X_{i..n}$ for the sequence $X$ with $v$ inserted at position $i$ ($1 \le i \le n+1$). We use
> ∅ for the empty store.

## 2. Supplement, Fig. 9 [Inst-Insert]

Same problem. Replace `R' = R[i := ∅]  W' = W[i := ∅]  T' = T[i := stale]` with:

```latex
R' = R_{1..i-1},\, \emptyset,\, R_{i..n} \quad
W' = W_{1..i-1},\, \emptyset,\, W_{i..n} \quad
T' = T_{1..i-1},\, \mathsf{stale},\, T_{i..n}
```

The [Inst-Insert] proof case (lines 363–371) already argues as if the cells were shifted and needs no change.
[Std-Delete] and [Inst-Delete] already use splice notation.

## 3. Supplement, §3 [Inst-Delete] proof case (lines 372–381)

The current text says the rule marks _j_ stale "if R*j ∩ W_i ≠ ∅". The rule actually uses ForwardStale (reads
**and** writes of cells below) and BackwardStale (cells above). The proof also never covers a clean cell above
\_i*, which is the case BackwardStale exists for. Replace the whole case with:

> • **[Inst-Delete].** Suppose $S\cdot I \overset{\mathsf{Delete}(i)}{\Longrightarrow} S'\cdot I'$. The rule
> sets $R''_i = W''_i = \emptyset$ and marks stale every cell $j$ with $\mathrm{ForwardStale}(R,W,W'',i,j)$ or
> $\mathrm{BackwardStale}(W,W'',i,j)$. It then removes position $i$, so cell $k > i$ of $I$ becomes cell $k-1$
> of $I'$. Because $W''_i = \emptyset$, these conditions reduce to
> $j > i \wedge W_i \cap (R_j \cup W_j) \neq \emptyset$ and $j < i \wedge j = \mathrm{LastWriter}(W,i,\ell)$
> for some $\ell \in W_i$. [Std-Delete] leaves the store unchanged, so $S$ and $S'$ have the same $\Sigma$.
>
> Let $j$ be clean in $I'$, and let $\hat{j}$ be its index in $I$: $\hat{j} = j$ if $j < i$, and
> $\hat{j} = j+1$ otherwise. Then $T_{\hat{j}} = \mathsf{clean}$. Well-formedness of $S\cdot I$ gives a witness
> $\Sigma'$ with (1) $C_{\hat{j}}; \Sigma \Downarrow O_{\hat{j}}\cdot\Sigma'\cdot R_{\hat{j}}\cdot W_{\hat{j}}$,
> (2) $\Sigma$ and $\Sigma'$ agree except on $\bigcup W_{\hat{j}+1..n}$, and (3) $R$ and $W$ are rerun
> consistent for $\hat{j}$. We show that $\Sigma'$ is a witness for $j$ in $I'$. Condition (1) holds unchanged,
> because the cell, its output, its read and write sets and $\Sigma$ are all the same.
>
> _Case $\hat{j} > i$._ Cell $\hat{j}$ was not marked by ForwardStale, so $W_i \cap R_{\hat{j}} = \emptyset$.
> NoReadAndWrite and NoReadAboveWrite still hold, because cell $j$'s own sets and the cells below it are
> unchanged. WriteAboveRead holds because $R_{\hat{j}} \subseteq \bigcup W_{1..\hat{j}-1}$ and
> $R_{\hat{j}} \cap W_i = \emptyset$ together give $R'_j \subseteq \bigcup W'_{1..j-1}$. NoWriteBelowRead
> holds because the cells above $j$ in $I'$ are the cells above $\hat{j}$ in $I$ without cell $i$. For (2), the
> cells below $j$ in $I'$ are exactly the cells below $\hat{j}$ in $I$.
>
> _Case $\hat{j} < i$._ NoReadAndWrite, WriteAboveRead and NoWriteBelowRead depend only on cell $j$ and the
> cells above it, which are unchanged. NoReadAboveWrite holds because
> $\bigcup W'_{j+1..n-1} \subseteq \bigcup W_{j+1..n}$. For (2), $\Sigma'$ differs from $\Sigma$ only on
> locations in $W_j$, so consider any $\ell \in W_j$ on which they differ. By (2), some cell below $j$ in $I$
> writes $\ell$. If that cell is not $i$, it is still below $j$ in $I'$. Otherwise $\ell \in W_i$, and since
> $\ell \in W_j$ with $j < i$, $\mathrm{LastWriter}(W,i,\ell)$ exists and is at least $j$. It is not $j$,
> because then BackwardStale would have marked $j$ stale. So some $k$ with $j < k < i$ has $\ell \in W_k$, and
> cell $k$ is below $j$ in $I'$. Hence $\Sigma$ and $\Sigma'$ agree except on $\bigcup W'_{j+1..n-1}$, and
> well-formedness holds.

Notes:

- The step "$\Sigma'$ differs from $\Sigma$ only on $W_j$" relies on the property the [Inst-Run] case uses at
  line 361 ("Σ and Σ′ differ only on W′ᵢ"). If it is not stated next to the evaluation judgment, add it there.
- The proof never uses the write-write half of ForwardStale. That half is conservative but harmless, so the rule
  can stay as it is.

## 4. Paper §4.5 File System Locations and State (lines 546–550)

Which version to use depends on whether the evaluation is rerun on `audit-fixes` (FIX_PLAN Phase 7).

**If the evaluation is rerun**, describe the new behavior:

> **4.5 File System Locations and State.** Cells that read or write files introduce dependencies on external
> state that may lead to rerun consistency violations. FlowBook assumes any files read by the notebook were
> written by an implicit cell above all others. It interposes on `open` and related I/O functions, including the
> native readers and writers of pandas, PyArrow and HDF5, to record file paths in the cell's read or write set.
> Every path is tracked except those in the Python installation, system directories, and temporary directories
> created by FlowBook and its libraries. Files are written to disk directly. Before a cell first writes a path,
> FlowBook saves the file's previous contents, or notes that it did not exist, and restores them if the run is
> blocked or raises. Shell commands (`!cmd`, `%%bash`) are outside FlowBook's guarantees; FlowBook warns about
> them and treats a shell cell as writing every file.

**If the evaluation is not rerun**, the published numbers come from the old code. That code held a notebook's
file writes in an overlay until `%commit_files` and tracked only paths under the notebook directory. Keep the
current text and add:

> By default FlowBook redirects writes under the notebook directory to an overlay that is committed to disk on
> request; files elsewhere are not tracked.

## 5. Paper §5 RQ1 (lines 657–658)

Replace "configured to record rerun consistency violations without blocking cells" with:

> with FlowBook's continue-after-violation mode enabled (`%continue_after_violation on`). In this mode FlowBook
> reports each violation but keeps the run instead of blocking it, so later cells execute on the same state a
> plain Jupyter run would produce. A cell whose run violated rerun consistency is left stale, never clean.

The last sentence is true only on `audit-fixes`. In the evaluated code, an accepted NoWriteBelowRead or
unrecoverable-mutation violation left the cell **clean**. If the evaluation is not rerun, drop that sentence or
say "is still reported as clean".
