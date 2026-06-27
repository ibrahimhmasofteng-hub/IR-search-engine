import sys, time
sys.path.insert(0, "src")
from ir_core import datasets
from ir_core.query_refinement import refine

queries = [t for _, t in datasets.iter_queries("beir/arguana")]
print("queries:", len(queries))

t0 = time.perf_counter()
for q in queries:
    refine(q, use_synonyms=True, use_spellcheck=True)
print(f"refine all once: {time.perf_counter() - t0:.1f}s")

# second pass = simulates the other 5 methods reusing the caches
t0 = time.perf_counter()
for _ in range(5):
    for q in queries:
        refine(q, use_synonyms=True, use_spellcheck=True)
print(f"5 more passes (cached): {time.perf_counter() - t0:.1f}s")
