# Item 2: prediction, written before any SEA-AD data was downloaded

Dataset: SEA-AD middle temporal gyrus MERFISH (27 donors, 140 genes).

**Prediction (as stated in the project plan):** leave-one-donor-out holds without context, and between-donor divergence is low.

**What will count** (thresholds fixed here, chosen before seeing the data):
- "Holds": mean leave-one-donor-out fraction of ceiling is within 15 points of the mean within-donor fraction. For reference, GBM lost 38 points, lung 52, mouse brain gained 9.
- "Low divergence": mean between-donor Jensen-Shannon divergence of the neighbor surroundings is below the GBM value of 0.079 bits.

**Caution fixed in advance:** cortex composition follows layer, so a depth-only baseline is run next to the model. A good model score that does not beat it means only that the model found the layer.
