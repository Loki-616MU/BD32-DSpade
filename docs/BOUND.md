# Approximation bound for partition-aware incremental peeling

This document states and proves what DSpade guarantees relative to exact peeling
(objective 3 of BD-32). Every quantity used by the theorems is computed by the code
(`dspade/dist`), and every theorem is checked numerically by `tests/test_bound.py` and by
the experiments in `experiments/`.

## 1. Setting

**Graph and density (as in Spade).** $G=(V,E)$ with vertex weights $a_u \ge 0$ and edge weights
$c_{uv} > 0$. For $S \subseteq V$,

$$f(S)=\sum_{u\in S}a_u+\sum_{(u,v)\in E,\;u,v\in S}c_{uv},\qquad g(S)=\frac{f(S)}{|S|},\qquad g^*=\max_{S\neq\emptyset} g(S).$$

The peeling weight of $u$ in $S$ is $w_u(S)=a_u+\sum_{v\in S,(u,v)\in E}c_{uv}$, so $f(S\setminus\{u\})=f(S)-w_u(S)$.

**Valid peeling sequence.** An order $u_1,\dots,u_n$ of $V$ with $S_0=V$, $S_i=S_{i-1}\setminus\{u_i\}$ is
*valid* if $w_{u_i}(S_{i-1})\le w_v(S_{i-1})$ for every $v\in S_{i-1}$. We write $\delta_i=w_{u_i}(S_{i-1})$.
*Exact peeling* returns the densest suffix $S_{ex}=\arg\max_i g(S_i)$ of a valid sequence of the whole graph.

**Partition.** $V=V_1\sqcup\dots\sqcup V_k$. An edge is *internal* if both endpoints lie in one part and a
*cut edge* otherwise. The **cut weight** of $u$ is $\chi(u)=\sum_{(u,v)\ \text{cut}}c_{uv}$.

**Ghost graph.** Partition $p$ keeps $G'_p=(V_p,E_p,a',c)$: its internal edges, and vertex weights
$a'_u=a_u+\chi(u)$. A cut edge is therefore never shipped to another partition; it only raises the vertex
weight of its endpoint. For $S\subseteq V_p$ we have $f'_p(S)=f(S)+\sum_{u\in S}\chi(u)$.

**What each partition maintains.** A valid peeling sequence $\sigma_p$ of $G'_p$ with removal weights
$\delta'_{p,i}$, updated incrementally (Section 5). From it, with a candidate budget $B$:

| Symbol | Meaning | How it is computed |
| --- | --- | --- |
| $C_p$ | candidates: the last $\min(B,\lvert V_p\rvert)$ vertices of $\sigma_p$ | slice of the sequence |
| $\theta_p$ | largest removal weight among the *non*-candidates of $p$ ($0$ if none) | prefix maximum of $\delta'_p$ |
| $U_p$ | $\max_i \delta'_{p,i}$ | maximum of $\delta'_p$ |
| $L_p$ | best **true** density of a suffix $T$ of $\sigma_p$: $g(T)=\big(\sum_{j\in T}\delta'_{p,j}-\sum_{u\in T}\chi(u)\big)/\lvert T\rvert$ | two suffix sums |

**Coordinator.** $C=\bigcup_p C_p$, $H=G[C]$ (the true induced subgraph: all internal and cut edges among
candidates, true vertex weights $a$). The coordinator runs exact peeling on $H$, which gives a set $S_H$ and
$U_H=\max_i\delta^H_i$. The answer is

$$\hat S=\text{the densest of } S_H \text{ and the } k \text{ local suffixes attaining } L_p ,\qquad \theta=\max_p\theta_p,\quad U=\max_pU_p .$$

## 2. Two standard facts

**Lemma 1 (peeling is a 1/2-approximation).** For any valid peeling sequence of a graph, the densest suffix
$S$ satisfies $g(S)\ge g^*/2$.

*Proof.* Let $S^*$ be optimal. For every $u\in S^*$, $w_u(S^*)\ge g^*$; otherwise
$g(S^*\setminus\{u\})=\frac{f(S^*)-w_u(S^*)}{|S^*|-1}>\frac{f(S^*)-g^*}{|S^*|-1}=g^*$ (if $|S^*|=1$ then
$w_u(S^*)=a_u=g^*$). Let $u_i$ be the first vertex of $S^*$ in the sequence, so $S^*\subseteq S_{i-1}$.
Every $v\in S_{i-1}$ has $w_v(S_{i-1})\ge\delta_i=w_{u_i}(S_{i-1})\ge w_{u_i}(S^*)\ge g^*$. Each edge weight is
counted at most twice in $\sum_{v\in S_{i-1}}w_v(S_{i-1})$, hence
$2f(S_{i-1})\ge\sum_{v\in S_{i-1}}w_v(S_{i-1})\ge g^*\,|S_{i-1}|$ and $g(S_{i-1})\ge g^*/2$. $\qquad\blacksquare$

**Lemma 2 (peeling upper bound).** For any valid peeling sequence, $g^*\le\max_i\delta_i$.

*Proof.* With $u_i$ as above, $\delta_i\ge w_{u_i}(S^*)\ge g^*$. $\qquad\blacksquare$

Both lemmas use only validity of the sequence, never the particular tie-breaking or the way the sequence
was obtained. This is what lets an incrementally maintained sequence inherit them (Section 5).

## 3. Guarantees of DSpade

**Theorem 1 (soundness).** $g(\hat S)\le g^*$, and $g(\hat S)$ is the true density in $G$ of a set of real
vertices.

*Proof.* A local suffix $T\subseteq V_p$ induces only internal edges of $p$, so the correction
$f(T)=f'_p(T)-\sum_{u\in T}\chi(u)$ is its true weight in $G$. $S_H\subseteq C$ and $H$ is the induced
subgraph, so $g_H(S_H)=g(S_H)$. $\qquad\blacksquare$

*Implementation note.* The correction subtracts two sums of similar size, which loses digits when cut
weights are many orders of magnitude larger than internal weights. The partitions therefore use the
corrected value only to *choose* their best suffix; when a local suffix becomes the answer, its density is
recomputed from its own vertex weights and internal edges (`PartitionWorker.suffix`), and the candidates'
true vertex weights are kept in their own array instead of being recovered as $a'_u-\chi(u)$.

**Theorem 2 (certificate without communication).** $g^*\le U=\max_pU_p$.

*Proof.* Take $p$ with $S^*\cap V_p\neq\emptyset$ and let $u$ be the first vertex of $S^*\cap V_p$ in
$\sigma_p$, removed at step $i$ from a remaining set $R\supseteq S^*\cap V_p$. Then

$$\delta'_{p,i}=a_u+\chi(u)+\sum_{v\in R,\,(u,v)\in E_p}c_{uv}\;\ge\;a_u+\sum_{v\in S^*\setminus V_p,\,(u,v)\in E}c_{uv}+\sum_{v\in S^*\cap V_p,\,(u,v)\in E}c_{uv}=w_u(S^*)\ge g^* .\qquad\blacksquare$$

**Theorem 3 (local guarantee, no boundary round).** For every non-empty partition let $T'_p$ be the suffix
of $\sigma_p$ with the largest *ghost* density and $\bar\chi=\max_p\frac{1}{|T'_p|}\sum_{u\in T'_p}\chi(u)\le\chi_{\max}=\max_u\chi(u)$. Then

$$\max_pL_p\;\ge\;\tfrac12 g^*-\bar\chi .$$

*Proof.* $f(S^*)=\sum_pf(S^*\cap V_p)+c(E_{cut}[S^*])$ and every cut edge inside $S^*$ is counted in $\chi$ of
both endpoints, so $\sum_pf'_p(S^*\cap V_p)\ge f(S^*)=g^*\sum_p|S^*\cap V_p|$. Hence some $p_0$ has
$g'_{p_0}(S^*\cap V_{p_0})\ge g^*$, and by Lemma 1 on $G'_{p_0}$, $g'_{p_0}(T'_{p_0})\ge g^*/2$. Its true
density is $g'_{p_0}(T'_{p_0})$ minus its average cut weight, and $L_{p_0}$ is at least that. $\qquad\blacksquare$

With no cut edges ($k=1$, or a partition that separates no edge) this is exactly Spade's guarantee
$g\ge g^*/2$. The loss term $\bar\chi$ is the average cut weight of a partition's densest *ghost* suffix
$T'_p$ (the largest such value over the partitions), a quantity every partition knows and reports.

**Theorem 4 (coverage).** Let $D\subseteq V$ and $\lambda$ be such that $w_u(D)\ge\lambda$ for all $u\in D$.
If $\lambda>\theta$ then $D\subseteq C$. In particular, if $g^*>\theta$ then $S^*\subseteq C$.

*Proof.* Fix $p$ with $D\cap V_p\neq\emptyset$ and let $u$ be the first vertex of $D\cap V_p$ in $\sigma_p$.
As in Theorem 2, its removal weight is at least $w_u(D)\ge\lambda>\theta_p$. Every non-candidate of $p$ has
removal weight at most $\theta_p$, so $u$ is a candidate; candidates are a suffix, so every later vertex of
$D\cap V_p$ is a candidate too. For $S^*$ use $w_u(S^*)\ge g^*$. $\qquad\blacksquare$

**Theorem 5 (main result: bound with the boundary round).**

1. $g^*\le\bar U:=\min\{U,\ \max(\theta,U_H)\}$.
2. If $\theta<g(\hat S)$ ("covered"), then $S^*\subseteq C$ and $g(\hat S)\ge g^*/2$: the same worst-case
   guarantee as exact peeling on one machine.
3. In every case $g(\hat S)\ge\tfrac12\max_{S\subseteq C}g(S)\ge\tfrac12\,(g^*-\ell_C)$ with
   $\ell_C=\big(f(S^*)-f(S^*\cap C)\big)/|S^*|$, and $g(\hat S)\ge\tfrac12g^*-\bar\chi$.

*Proof.* (1) If $g^*>\theta$, Theorem 4 gives $S^*\subseteq C$, so $g^*=g^*(H)\le U_H$ by Lemma 2 on $H$;
otherwise $g^*\le\theta$. Combine with Theorem 2. (2) $g^*\ge g(\hat S)>\theta$, so $S^*\subseteq C$ and
Lemma 1 on $H$ gives $g(\hat S)\ge g(S_H)\ge g^*(H)/2=g^*/2$. (3) If $S^*\cap C=\emptyset$ then
$\ell_C=g^*$ and the claim is $g(\hat S)\ge 0$. Otherwise Lemma 1 on $H$ gives
$g(\hat S)\ge\tfrac12\max_{S\subseteq C}g(S)\ge\tfrac12 g(S^*\cap C)$, and
$g(S^*\cap C)=f(S^*\cap C)/|S^*\cap C|\ge f(S^*\cap C)/|S^*|=g^*-\ell_C$ because $f\ge 0$. The last
inequality is Theorem 3. $\qquad\blacksquare$

**Corollary 6 (versus exact peeling).** Let $S_{ex}$ be the output of exact peeling of $G$, so
$g^*/2\le g(S_{ex})\le g^*$. Then, after every batch,

$$\tfrac12\,g(S_{ex})-\min\{\bar\chi,\ \tfrac12\ell_C\}\;\le\;g(\hat S)\;\le\;2\,g(S_{ex}),\qquad g(S_{ex})-g(\hat S)\;\le\;\bar U-g(\hat S),$$

and in the covered case $g(\hat S)\ge\tfrac12\,g(S_{ex})$. The right-hand gap $\bar U-g(\hat S)$ and the
ratio $\rho=g(\hat S)/\bar U\le g(\hat S)/g^*\le g(\hat S)/g(S_{ex})$ are **computed online** from quantities the system already
has, so every reported answer carries a certified approximation ratio, without ever running exact peeling.

**Why the cut term cannot be dropped (tightness of the local phase).** Take a clique $K_m$ with unit
weights, $g^*=(m-1)/2$, split evenly over $k$ partitions. Each partition sees $K_{m/k}$, so
$\max_pL_p=(m/k-1)/2\approx g^*/k$: without a boundary round the answer degrades with $k$, so some
term that depends on the cut is unavoidable (the example shows the degradation, not that the constant in
front of $\bar\chi$ is the best possible). With $B\ge m/k$, and as long as no other vertex of a partition
has a removal weight above the clique's, the ghost weights $\chi(u)=m-m/k$ put every clique vertex at the
end of its local sequence, the coordinator receives the whole clique and returns $g^*$ exactly.

## 4. Communication bound

**Theorem 7.** In one micro-batch with $|\Delta E|$ new edges, $k$ partitions and budget $B$:

| Step | Records sent |
| --- | --- |
| routing the batch | $\le 4|\Delta E|$ (an internal edge to one partition, a cut edge to two, and at most two new-vertex placements per edge) |
| local summaries (round 1) | $\le kB$ candidate (id, vertex weight) pairs $+\ O(k)$ scalars |
| candidate set broadcast | $\le kB$ ids to each of $k$ partitions |
| candidate edges (round 2) | at most $2\min\{|E|,\binom{kB}{2}\}$ aggregated pair records |

The cross-partition traffic of the maintenance itself is $O(k^2B+\min\{|E|,k^2B^2\})$, **independent of
$|V|$, of the accumulated $|E|$ beyond the candidate graph, and of the number of batches processed**. No
partition ever receives another partition's adjacency lists or peeling sequence.

*Proof.* Counting. Every edge is kept in the *report list* of exactly one endpoint (the one with the
smaller degree when the edge arrived), so it is emitted by one partition; a partition sums parallel edges
of a pair before sending, and a pair can be reported by at most the two partitions of its endpoints.
$\qquad\blacksquare$

The work of a partition in round 2 is the total length of the report lists of its candidates (one binary
search in $C$ per entry) plus sorting the entries found. An edge between a popular account and an ordinary
one sits in the ordinary account's list, so the long adjacency list of a star-like hub is never walked.
This is a heuristic for payment graphs, not a worst-case bound: a vertex whose neighbours all had a higher
degree when its edges arrived keeps all of them.

## 5. The bounds do not drift over time

**Theorem 8.** If every $\sigma_p$ is a valid peeling sequence of the current $G'_p$ after each batch, then
Theorems 1-7 hold after each batch for the current graph. The error does not accumulate with the number
of batches.

*Proof.* The proofs above use only validity of $\sigma_p$ for the current $G'_p$ and the current values of
$\chi$. A cut-edge insertion is a vertex-weight increase in two ghost graphs; an internal insertion is an
edge insertion in one. Both are handled by the incremental reordering of Section 5.1, which returns a
valid sequence. $\qquad\blacksquare$

### 5.1 Incremental reordering (Spade, generalised to a batch with vertex-weight increases)

For one partition, let the old valid sequence be $u_1,\dots,u_n$ with removal weights $\delta_i$ and old
suffixes $S^{old}_j=\{u_j,\dots,u_n\}$. A batch only *raises* weights ($a\ge 0$, $c>0$).

*New vertices* are put at the front of the sequence with $\delta=0$ before the batch is applied. That is
valid: a vertex without edges and weight has peeling weight $0$, the minimum possible.

*Credits.* Inserting the batch gives every vertex a credit $\mathrm{inc}(u)$ and a counter
$\mathrm{cnt}(u)$ of its entries: an added vertex weight credits its vertex; a new edge credits the endpoint
that is removed *earlier* in the old sequence (only that endpoint sees the edge at its removal time).

*The pass* scans positions upward from the first credited vertex. It keeps a heap $T$ of *postponed*
vertices with their current peeling weight in the set $R$ of vertices not yet emitted. When the scan is at
position $j$, $R=T\sqcup S^{old}_j$. At $u_j$:

- if $\mathrm{cnt}(u_j)>0$, the vertex is pushed into $T$ with weight $\delta_j+\mathrm{inc}(u_j)$, and every
  unscanned neighbour $y$ receives the credit $c_{u_jy}$ (the postponed vertex is still present at $y$'s turn);
- otherwise, if $\min T<\delta_j$, the top $t$ of $T$ is emitted with its current weight; the weights of its
  neighbours in $T$ are lowered and the credits it gave to unscanned neighbours are taken back;
- otherwise $u_j$ is emitted with $\delta_j$.

When $T$ is empty the pass jumps to the next credited position; the untouched remainder keeps its order.

*Invariant.* For every unscanned vertex $y$,
$\mathrm{inc}(y)=\Delta a_y+\sum_{\text{new }(y,z),\ z\text{ later than }y}c_{yz}+\sum_{t\in T}c_{ty}$ and
$\mathrm{cnt}(y)$ is the number of terms. It holds after the insertion ($T=\emptyset$) and is kept by a push
(which adds the terms of the pushed vertex, new edges included) and by a pop (which removes them). Hence at
the scan front the current weight of $u_j$ in $R$ is exactly $\delta_j+\mathrm{inc}(u_j)$: $\delta_j$ is its
old weight in $S^{old}_j$, the first two terms are what the batch added inside $S^{old}_j$, the third is its
weight towards $T$. In particular $\mathrm{cnt}(u_j)=0$ means that the weight is still $\delta_j$ *and*
$u_j$ has no neighbour in $T$.

*Validity.* Every unscanned $u_m$ ($m>j$) has current weight in $R$ at least its old weight in
$S^{old}_j$ (weights only grew and $R\supseteq S^{old}_j$), which is at least $\delta_j$ because the old
sequence was valid. So when $u_j$ is emitted with $\mathrm{cnt}(u_j)=0$ and $\delta_j\le\min T$ it is a
minimum of $R$, and since it has no neighbour in $T$ no weight in $T$ changes. When the top $t$ of $T$ is
emitted with weight below $\delta_j$ it is a minimum of $R$ for the same reason. *Jump.* Credits created
during the pass all come from members of $T$ and are taken back when they leave; with $T=\emptyset$ only
insertion credits are left, so no vertex between the scan front and the next credited position has a changed
weight, $R$ equals the old suffix there, and the old order stays valid. $\qquad\blacksquare$

The implementation (`dspade/core/fast.py`) is additionally property-tested: after every batch of random
streams the sequence is checked from first principles with `is_valid_peeling`.

## 6. Reading the bound

- The guarantee is expressed in the two quantities a deployment controls: the **cut weight** $\chi$
  (lowered by a partitioner that keeps heavy edges inside a partition) and the **budget** $B$
  (which lowers $\theta$).
- "Covered" batches have the same $1/2$ guarantee as single-machine Spade; uncovered batches still carry
  the certified ratio $\rho$.
- The worst-case factor $1/2$ is the factor of exact peeling itself; the measured ratio
  $g(\hat S)/g(S_{ex})$ is reported in the experiments and is much closer to 1.
