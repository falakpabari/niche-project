"""Copy the result tables and figures that the report uses into outputs/ (run from anywhere)."""
import os, shutil

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TABLES = """step9/results_r1_lopo.csv step9/results_baselines_table.csv step9/results_r3p_distance.csv step9/results_r3p_flags.csv
step9/results_9_2_learning_curve.csv step9/results_9_1c_calibration.csv step9/results_c1_patient_table.csv step9/results_d2_table.csv
step9/results_lopo_scales_table.csv step10/results_step10_summary.csv step10/results_g0b_table.csv step10/results_g0d_table.csv
step10/results_m1_table.csv step10/results_tangram_heldout.csv step10/results_tangram_scrna.csv step10/results_patient_similarity.csv
step10/results_delaunay_checks.csv step11/results_1a_table.csv step11/results_1b.csv step11/results_1d_table.csv step11/results_1e_table.csv
step11/results_2c_seaad_table.csv step11/results_3_table_lopo.csv step11/results_3_table_within.csv step11/results_3_table_scrna.csv
external/ring_js_dataset_summary.csv external/ring_js_vs_lopo_loss.csv external/breast/results_breast_within.csv
external/breast/results_breast_scffpe_distance.csv external/results_nsclc_pooled_table.csv external/results_brain_pooled_table.csv""".split()
FIGURES = """step10/step10_summary.png step11/fig_3_population_context.png external/ring_js_vs_lopo_loss.png external/external_baselines.png
external/breast/breast_summary.png step10/delaunay_checks.png""".split()

for kind, files in (("tables", TABLES), ("figures", FIGURES)):
    for f in files:
        dst = os.path.join(ROOT, "outputs", kind, f.split("/", 1)[0] if kind == "tables" else "")
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(ROOT, f), os.path.join(dst, os.path.basename(f)))
print("copied", len(TABLES), "tables and", len(FIGURES), "figures to outputs/")
