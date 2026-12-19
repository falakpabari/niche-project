"""spatialkit: the single source of spatial-graph, neighborhood-composition, holdout-design and noise-ceiling code for the BMCS 4480 (niche-project) and COMS 4762
(sherlock-spatial) repositories. Standalone: numpy, scipy, pandas only (squidpy not required). See README.md for the score-type -> ceiling mapping."""
from .graphs import build_graph, graph_stats, delaunay_edges, choose_cap, adjacency
from .composition import neighbor_composition, neighbor_counts
from .holdout import tile_ids, holdout_tiles, holdout_block, holdout_random, block_folds, leave_one_group_out
from .splithalf import (ceiling, reliability, ceiling_bound, bound_from_reliability, spearman_brown, r2, split_half_ceiling, split_half_reliability, split_half_halves, split_half_stats, half_rho, ceilings, ceilings_int,
                        effects, effects_int, flat_r, cen, keep_labels, N_HALF)
__version__ = "0.2.0"
