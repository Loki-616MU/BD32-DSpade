"""Smallest end-to-end use of the library: a synthetic UPI-like stream, four partitions,
one result per batch, compared with exact peeling of the whole graph at the end.

    PYTHONPATH=. python examples/quickstart.py      (or after `pip install -e .`)
"""
from dspade import DSpade, edge_weights, make_upi, static_peel_fast
from dspade.eval.metrics import prf, union_vertices

stream = make_upi(n_users=20_000, n_merchants=1_000, n_tx=200_000, n_rings=6, seed=7)
w = edge_weights(stream, "DW")                      # log(1 + amount)
engine = DSpade(k=4, budget=512, partitioner="affinity", top_m=6, max_size=200)

batch = 20_000
for lo in range(0, stream.src.size, batch):
    hi = lo + batch
    r = engine.process_batch(stream.src[lo:hi], stream.dst[lo:hi], w[lo:hi])
    print(f"batch {r.batch_id:2d}  density {r.density:8.3f}  size {r.size:4d}  "
          f"certified ratio {r.ratio:.3f}  covered {r.covered}  from {r.source}")

exact = static_peel_fast(stream.n_nodes, stream.src, stream.dst, w)
print(f"exact peeling of the whole graph: density {exact.best_density:.3f}; "
      f"DSpade / exact = {r.density / exact.best_density:.4f}")
score = prf(union_vertices(r.communities), stream.node_label)
print(f"{len(r.communities)} communities reported: precision {score['precision']:.2f}, "
      f"recall {score['recall']:.2f}, F1 {score['f1']:.2f} against the planted fraud rings")
