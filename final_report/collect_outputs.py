"""Copy the result tables and figures that the report uses into outputs/ (run from anywhere)."""
import os, shutil

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TABLES = """experiments/09_transfer_lopo/results_r1_lopo.csv experiments/09_transfer_lopo/results_baselines_table.csv experiments/09_transfer_lopo/results_r3p_distance.csv experiments/09_transfer_lopo/results_r3p_flags.csv
experiments/09_transfer_lopo/results_9_2_learning_curve.csv experiments/09_transfer_lopo/results_9_1c_calibration.csv experiments/09_transfer_lopo/results_c1_patient_table.csv experiments/09_transfer_lopo/results_d2_table.csv
experiments/09_transfer_lopo/results_lopo_scales_table.csv experiments/10_context/results_step10_summary.csv experiments/10_context/results_g0b_table.csv experiments/10_context/results_g0d_table.csv
experiments/10_context/results_m1_table.csv experiments/10_context/results_tangram_heldout.csv experiments/10_context/results_tangram_scrna.csv experiments/10_context/results_patient_similarity.csv
experiments/10_context/results_delaunay_checks.csv experiments/11_assumptions/results_1a_table.csv experiments/11_assumptions/results_1b.csv experiments/11_assumptions/results_1d_table.csv experiments/11_assumptions/results_1e_table.csv
experiments/11_assumptions/results_2c_seaad_table.csv experiments/11_assumptions/results_3_table_lopo.csv experiments/11_assumptions/results_3_table_within.csv experiments/11_assumptions/results_3_table_scrna.csv
experiments/external/ring_js_dataset_summary.csv experiments/external/ring_js_vs_lopo_loss.csv experiments/external/breast/results_breast_within.csv
experiments/external/breast/results_breast_scffpe_distance.csv experiments/external/results_nsclc_pooled_table.csv experiments/external/results_brain_pooled_table.csv""".split()
FIGURES = """experiments/10_context/step10_summary.png experiments/11_assumptions/fig_3_population_context.png experiments/external/ring_js_vs_lopo_loss.png experiments/external/external_baselines.png
experiments/external/breast/breast_summary.png experiments/10_context/delaunay_checks.png""".split()

# folder names under outputs/tables/ keep the short step names
OUT_DIR = {"09_transfer_lopo": "step9", "10_context": "step10", "11_assumptions": "step11", "external": "external"}

for kind, files in (("tables", TABLES), ("figures", FIGURES)):
    for f in files:
        dst = os.path.join(ROOT, "outputs", kind, OUT_DIR[f.split("/")[1]] if kind == "tables" else "")
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(ROOT, f), os.path.join(dst, os.path.basename(f)))
print("copied", len(TABLES), "tables and", len(FIGURES), "figures to outputs/")
