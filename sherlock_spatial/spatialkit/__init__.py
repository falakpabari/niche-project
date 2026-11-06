"""spatialkit: spatial-graph, neighborhood-composition, holdout and noise-ceiling utilities, lifted from the BMCS 4480 pipeline
(niche-project/src: 02_graphs.py, 03_composition_niches.py, 09_noise_ceiling.py, mlplib.py) for reuse in the COMS 4762 SHERLOCK project.
Standalone: depends only on numpy, scipy (squidpy is not required)."""
from .graphs import build_graph, graph_stats
from .composition import neighbor_composition
from .holdout import tile_ids, holdout_block, holdout_random
from .ceiling import split_half_ceiling, r2, spearman_brown
