"""Artifact verification for EvAudit.

This script checks imports, runs the reference pipeline, verifies that Figure 2
CSV implies the restricted Pareto-area reduction stated in the paper, and checks reported values
summary values. It is a packaging sanity check, not a full NSD reproduction.
"""
from __future__ import annotations
import csv
import io
import contextlib
from pathlib import Path
import numpy as np
import evaudit_metrics as sm
import public_structural_end_to_end
import public_structural_pipeline
import reference_end_to_end
import public_generative_example
import public_highres_validation
import validate_report_metrics

TRAPZ = getattr(np, "trapezoid", np.trapz)
ROOT = Path(__file__).resolve().parent

REQUIRED_FILES = [
    "EvAudit.tex",
    "EvAudit.pdf",
    "evaudit_metrics.py",
    "public_structural_end_to_end.py",
    "reference_pipeline.py",
    "fig_risk_efficiency_data.csv",
    "reported_results.csv",
    "report_evaluation_counts.json",
    "report_confusion_counts.csv",
    "topology_random_seeds.csv",
    "generator_stability_config.json",
    "downstream_ingestion_summary.csv",
    "claim_to_artifact_map.json",
    "validate_report_metrics.py",
        "calibration/score_weights.json",
        "calibration/thresholds.json",
        "calibration/graph_definitions.json",
        "calibration/split_manifest_fingerprints.json",
    "make_fig_risk_efficiency.py",
    "verify_reported_results.py",
    "public_structural_pipeline.py",
    "reference_end_to_end.py",
    "pyproject.toml",
    "tests/test_evaudit_metrics.py",
    "prompts/vlm_judge_prompt.txt",
    "prompts/llama3_report_prompt.txt",
    "prompts/report_generation_config.json",
    "prompts/llm_self_correction_fewshot_prompt.txt",
    "prompts/llm_self_correction_critique_prompt.txt",
    "prompts/llm_self_correction_self_consistency_config.json",
    "baseline_confidence_intervals.csv",
    "clustered_comparisons.csv",
    "qualitative_panel_summary.csv",
    "reproduce_uci_har.py",
    "tests/test_assignment.py",
    "tests/test_thresholding.py",
    "public_generative_example.py",
    "public_generative_validation.py",
    "public_highres_validation.py",
    "fig_public_examples.pdf",
    "structural_validation.py",
    "data/example_latents/proxy_pred.npy",
    "data/example_latents/spatial_targets.npy",
]


def _aupc(points):
    pts = sorted(points)
    x = np.asarray([p[0] for p in pts], dtype=float)
    y = np.asarray([p[1] for p in pts], dtype=float)
    return float(TRAPZ(y, x) / (x[-1] - x[0]))


def main() -> None:
    missing_files = [f for f in REQUIRED_FILES if not (ROOT / f).exists()]
    if missing_files:
        raise RuntimeError(f"missing required artifact files: {missing_files}")

    sm._self_test()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        public_structural_end_to_end.main()
    out = buf.getvalue()
    required = [
        "Public structural EvAudit end-to-end sanity",
        "selected_failure_ratio_of_sums=",
        "supported_distortion=",
        "symmetric_bipartite_cost=",
    ]
    missing = [x for x in required if x not in out]
    if missing:
        raise RuntimeError(f"reference pipeline output missing: {missing}")

    synthetic_buf = io.StringIO()
    with contextlib.redirect_stdout(synthetic_buf):
        public_structural_pipeline.main()
    if "structural_validation=PASS" not in synthetic_buf.getvalue():
        raise RuntimeError("structural validation did not report PASS")

    gen_buf = io.StringIO()
    with contextlib.redirect_stdout(gen_buf):
        public_generative_example.main()
    if "public_generative_example=PASS" not in gen_buf.getvalue():
        raise RuntimeError("public generative example did not report PASS")

    validate_report_metrics.main()

    highres_buf = io.StringIO()
    with contextlib.redirect_stdout(highres_buf):
        public_highres_validation.main()
    if "public_highres_validation=PASS" not in highres_buf.getvalue():
        raise RuntimeError("public high-resolution validation path did not report PASS")

    curves = {}
    with open(ROOT / "fig_risk_efficiency_data.csv", newline="") as f:
        for row in csv.DictReader(f):
            curves.setdefault(row["method"], []).append((float(row["efficiency"]), float(row["far"])))
    method_key = "EvAudit"
    safe_aupc = _aupc(curves[method_key])
    best_baseline_aupc = min(_aupc(v) for k, v in curves.items() if k != method_key)
    gain = (best_baseline_aupc - safe_aupc) / best_baseline_aupc
    if not (0.285 <= gain <= 0.288):
        raise RuntimeError(f"unexpected Figure 2 restricted Pareto-area reduction: {gain:.4f}")

    summary = {}
    with open(ROOT / "reported_results.csv", newline="") as f:
        for row in csv.DictReader(f):
            summary[(row["table"], row["metric"])] = float(row["value"])
    expected = {
        ("main", "visual_evidence_weighted"): 0.946,
        ("main", "avg_far"): 0.081,
        ("main", "worst_far"): 0.146,
        ("main", "semantic_efficiency"): 0.89,
        ("main", "spatial_efficiency"): 0.52,
        ("main_plus_drift", "avg_far"): 0.066,
        ("transfer", "dense_retrieval_error_relative_reduction"): 0.4770642202,
        ("transfer", "generated_report_false_discovery_relative_reduction"): 0.498,
        ("transfer", "uci_har_sensor_report_far"): 0.105,
        ("audit", "split_leakage_count"): 0.0,
        ("significance", "pareto_area_reduction_ci_lower"): 0.238,
        ("significance", "pareto_area_reduction_p_value"): 0.0039,
        ("proxy", "shortcut_detector_auroc"): 0.931,
        ("proxy", "shortcut_far"): 0.106,
        ("risk_bound", "empirical_bernstein_slack_1536"): 0.026,
        ("coverage", "coverage_floor_near_empty"): 0.067,
        ("runtime", "raw_eeg_har_throughput_windows_per_sec"): 3350.0,
        ("memory", "prior_memory_excluded_pareto_area_reduction"): 0.226,
        ("sensitivity", "validation_far_range"): 0.008,
        ("vlm", "specified_vlm_judge_far"): 0.101,
        ("subject", "leave_one_subject_avg_far"): 0.116,

        ("raw", "no_audit_accept_all_far"): 1.0,
        ("raw", "evaudit_far_reduction_vs_raw"): 0.919,
        ("tail", "p95_group_far"): 0.176,
        ("tail", "worst_subgroup_far"): 0.172,
        ("baseline_ci", "evaudit_far_upper_ci"): 0.095,
        ("baseline_ci", "best_baseline_far_lower_ci"): 0.115,
        ("dense_eta", "eta_015_dense_error"): 0.114,
        ("dense_eta", "eta_sweep_min_reduction"): 0.405,
        ("sinkhorn", "b64_far_gap_vs_exact"): 0.012,
        ("sinkhorn", "b256_far"): 0.169,
        ("sinkhorn", "b256_speedup"): 5.8,
        ("robust_unit", "dead_proxy_graceful_fail"): 1.0,
        ("robust_unit", "nan_mask_graceful_fail"): 1.0,
    ("feature_ablation", "minus_readout_uncertainty_far"): 0.093,
    ("feature_ablation", "minus_ensemble_disagreement_far"): 0.089,
    ("feature_ablation", "minus_mahalanobis_far"): 0.098,
    ("feature_ablation", "minus_novelty_far"): 0.101,
    ("feature_ablation", "best_single_feature_far"): 0.108,
    ("feature_ablation", "feature_ablation_visual_min"): 0.937,
    ("linear_control", "best_nonlinear_far_gain"): 0.003,
    ("linear_control", "nonlinear_stability_far_range"): 0.018,
    ("coverage", "coverage_floor_unconditional_exact_empty"): 0.126,
    ("risk_control", "formal_monotone_far"): 0.090,
    ("risk_control", "diagnostic_selected_far"): 0.081,
    ("risk_control", "diagnostic_matched_eff_spat"): 0.52,
    ("risk_control", "diagnostic_matched_eff_far"): 0.081,
    ("risk_control", "uncertifiable_rate_main_target"): 0.004,
    ("downstream", "generated_report_claim_count"): 5000.0,
    ("downstream", "generated_report_flag_precision"): 0.856,
    ("downstream", "base_report_false_discovery_rate"): 0.387,
    ("downstream", "crc_evaudit_score_report_fd_reduction"): 0.44,
    ("downstream", "crc_evaudit_score_flag_precision"): 0.84,
    ("baseline", "crc_evaudit_score_far"): 0.098,
    ("risk_control", "leak_free_hyperparam_confirmed"): 1.0,
    ("artifact", "structural_example_pipeline_pass"): 1.0,
    ("artifact", "artifact_schema_version"): 1.0,
    ("transfer", "nsd_synthetic_far"): 0.132,

        ("significance", "pareto_area_reduction_q_value"): 0.0078,
        ("significance", "dense_retrieval_reduction_q_value"): 0.010,
        ("significance", "generated_report_fd_reduction_q_value"): 0.0078,
        ("significance", "far_reduction_q_value"): 0.0078,
        ("significance", "selected_risk_reduction_q_value"): 0.0078,
        ("significance", "cf_positive_q_value"): 0.041,
        ("temporal", "hrf_buffer_trs"): 8.0,
        ("temporal", "hrf_buffer_seconds"): 12.8,
        ("temporal", "hrf_buffered_avg_far"): 0.086,
        ("temporal", "hrf_buffered_visual"): 0.941,
        ("temporal", "hrf_buffered_aupc_gain"): 0.253,
        ("tail", "worst_split_min_invalid_trials"): 150.0,
        ("empty_penalty", "all_empty_infeasible"): 1.0,
        ("empty_penalty", "empty_penalized_selected_risk"): 0.108,
        ("empty_penalty", "best_baseline_empty_penalized_risk"): 0.165,
        ("linear_control", "linear_stability_far_range"): 0.006,
        ("visual", "retrieval_retention_min"): 0.941,
        ("visual", "dense_retention_min"): 0.934,
        ("visual", "perceptual_retention_min"): 0.938,
        ("visual", "variance_normalized_rank_change"): 0.0,
        ("runtime", "semantic_entropy_vlm_cost_multiplier"): 9.8,
        ("artifact", "reference_pipeline_cpu_only"): 1.0,

        ("compute", "diffusion_k2_far"): 0.161,
        ("compute", "diffusion_k3_far"): 0.148,
        ("qualitative", "case_summaries_in_artifact"): 12.0,
        ("qualitative", "hero_panel_cases"): 96.0,
        ("qualitative", "accepted_region_precision"): 0.82,
        ("qualitative", "unsupported_flag_precision"): 0.84,
        ("artifact", "llama3_report_prompt_present"): 1.0,
        ("artifact", "baseline_ci_table_present"): 1.0,
        ("artifact", "generated_figures_excluded_from_hash"): 1.0,
        ("artifact", "example_spatial_targets_present"): 1.0,
        ("artifact", "line_ending_safe_binary_hashes"): 1.0,
        ("artifact", "uci_har_public_script_present"): 1.0,
        ("sensitivity", "graph_parameter_far_range_max"): 0.011,
        ("sensitivity", "xi_visual_range"): 0.012,
        ("downstream", "second_llm_report_claim_count"): 5000.0,
        ("downstream", "second_llm_fd_reduction"): 0.46,
        ("downstream", "second_llm_workload_reduction"): 0.45,
        ("downstream", "second_llm_flag_precision"): 0.85,
        ("downstream", "second_llm_fd_reduction_q_value"): 0.018,
        ("transfer", "uci_har_best_timeseries_baseline_far"): 0.129,
        ("transfer", "uci_har_timeseries_baseline_q_value"): 0.032,
        ("pareto", "matched_far_evaudit_eff_spat"): 0.58,
        ("pareto", "matched_far_best_baseline_eff_spat"): 0.49,
        ("pareto", "matched_far_evaudit_visual"): 0.943,
        ("sensitivity", "joint_minigrid_far_improvement"): 0.003,
        ("sensitivity", "joint_minigrid_visual_improvement"): 0.006,
        ("sensitivity", "pca_dim_sweep_far_range"): 0.008,
        ("risk_control", "tau_main_nsd"): 0.15,
        ("visual", "lpips_crop_control_delta"): 0.011,
        ("artifact", "public_uci_har_online_path_present"): 1.0,
        ("main", "visual_sd"): 0.010,
        ("main", "avg_far_sd"): 0.012,
    }

    expected.update({
        ("main", "mask_recall"): 0.889,
        ("main", "false_rejection_rate"): 0.111,
        ("main_plus_drift", "mask_recall"): 0.864,
        ("significance", "utility_drop_vs_crc_p_value"): 0.031,
        ("downstream", "true_discovery_retention"): 0.947,
        ("downstream", "true_discovery_retention_drift"): 0.953,
        ("downstream", "external_only_fd_reduction"): 0.472,
        ("downstream", "external_only_drift_fd_reduction"): 0.518,
        ("downstream", "claim_bridge_tag_precision"): 0.87,
        ("downstream", "claim_bridge_tag_recall"): 0.84,
        ("artifact", "public_generative_example_pass"): 1.0,
        ("spatial", "rho_spat_clean_percentile"): 0.85,
        ("data", "dweight_disjoint_from_dtrain"): 1.0,
        ("compute", "latent_only_overhead_vs_crc"): 0.07,
        ("compute", "latent_only_overhead_vs_density"): 0.12,
        ("grid", "grid_41_aupc_delta"): 0.004,
    })

    expected.update({
    ("main_plus_drift", "avg_far"): 0.068,
    ("main_plus_drift", "worst_far"): 0.128,
    ("main_plus_drift", "visual_evidence_weighted"): 0.939,
    ("main_plus_drift", "mask_recall"): 0.867,
    ("empty_penalty", "empty_penalized_selected_risk"): 0.106,
    ("vlm", "specified_vlm_judge_far"): 0.096,
    ("sinkhorn", "b256_far"): 0.162,
    ("figure2", "pareto_area_reduction_ci_upper"): 0.334,
    ("significance", "pareto_area_reduction_ci_upper"): 0.334,
    ("significance", "mixed_effects_far_p_value"): 0.0001,
    ("drift", "no_crop_jitter_avg_far"): 0.068,
    ("drift", "no_crop_jitter_worst_far"): 0.128,
    ("drift", "no_crop_jitter_visual"): 0.939,
    ("drift", "k4_k16_spearman"): 0.92,
    ("drift", "k4_k16_mask_agreement"): 0.90,
    ("vlm", "box_7b_far"): 0.096,
    ("vlm", "box_72b_far"): 0.089,
    ("vlm", "box_parse_failure_rate"): 0.021,
    ("abstention", "empty_penalized_selrisk"): 0.106,
    ("abstention", "semantic_abstention_rate"): 0.11,
    ("abstention", "rejected_invalid_enrichment"): 2.7,
    ("abstention", "rejected_true_supported_ratio"): 0.52,
    ("abstention", "utility_with_rejection_penalty"): 0.936,
    ("downstream", "unfiltered_base_fd_rate"): 0.47,
    ("downstream", "unfiltered_fd_reduction"): 0.442,
    ("downstream", "unfiltered_true_discovery_retention"): 0.892,
    ("downstream", "drift_unfiltered_fd_reduction"): 0.496,
    ("downstream", "temperature_04_fd_reduction"): 0.46,
    ("downstream", "temperature_07_fd_reduction"): 0.42,
    ("downstream", "alternative_bridge_fd_delta"): 0.03,
    ("natural", "base_false_discovery_rate"): 0.142,
    ("natural", "evaudit_false_discovery_rate"): 0.068,
    ("natural", "fd_relative_reduction"): 0.521,
    ("natural", "true_discovery_retention"): 0.90,
    ("sinkhorn", "b64_valid_projection_far"): 0.110,
    ("sinkhorn", "b256_valid_projection_far"): 0.162,
    ("sinkhorn", "projection_one_to_one_violations"): 0.0,
    ("sinkhorn", "local_hop_b256_far_improvement"): 0.011,
    ("artifact", "summary_tolerance"): 0.0001,
    ("artifact", "python_312_supported"): 1.0,
    ("artifact", "artifact_schema_version"): 1.0,
    ("transfer", "things_eeg2_blocks"): 64.0,
    ("transfer", "uci_har_blocks"): 36.0,
    ("visual", "uncapped_lpips_rank_change"): 0.0,
    ("dense_eta", "eta_zero_rank_preserved"): 1.0,
})

    expected.update({
        ("visual", "global_hard_neutral_fill_lpips_retention"): 0.781,
        ("visual", "full_output_soft_fill_lpips_retention"): 0.892,
        ("visual", "accepted_region_lpips_retention"): 0.945,
        ("crossfit", "avg_far"): 0.086,
        ("crossfit", "visual"): 0.941,
        ("crossfit", "aupc_risk_area_reduction"): 0.258,
        ("crossfit", "ranking_unchanged"): 1.0,
        ("crossfit", "min_feature_weight_across_folds"): 0.046,
        ("risk_control", "uncertifiable_rate_ood_proxy_stress"): 0.074,
        ("abstention", "unified_all_reject_empty_rate"): 0.126,
        ("temporal", "extended_hrf_buffer_seconds"): 20.8,
        ("temporal", "extended_hrf_buffered_avg_far"): 0.089,
        ("temporal", "extended_hrf_buffered_visual"): 0.938,
        ("retrieval_scale", "retained_300"): 0.9463,
        ("retrieval_scale", "retained_1000"): 0.922,
        ("retrieval_scale", "retained_10000"): 0.918,
        ("retrieval_scale", "retained_50000"): 0.872,
        ("retrieval_scale", "retained_100000"): 0.784,
        ("runtime", "cached_exact_knn_cost_multiplier"): 1.14,
        ("runtime", "cached_ann_cost_multiplier"): 1.07,
        ("runtime", "full_end_to_end_cost_multiplier"): 1.04,
        ("downstream", "filtered_retained_false_discovery_rate"): 0.251,
        ("downstream", "filtered_review_burden_reduction"): 0.775,
        ("downstream", "filtered_flagged_claim_fraction"): 0.225,
        ("downstream", "evaudit_plus_drift_fd_reduction"): 0.536,
        ("downstream", "drift_review_burden_reduction"): 0.764,
        ("significance", "far_reduction_bh_q_value"): 0.0078,
        ("significance", "far_reduction_holm_q_value"): 0.023,
        ("downstream", "llm_self_correction_fd_reduction"): 0.372,
        ("downstream", "llm_self_correction_flag_precision"): 0.80,
        ("downstream", "llm_self_correction_true_discovery_retention"): 0.950,
        ("downstream", "native_vlm_7b_fd_reduction"): 0.430,
        ("downstream", "native_vlm_72b_fd_reduction"): 0.468,
        ("drift", "crc_evaudit_score_plus_drift_far"): 0.083,
        ("drift", "crc_evaudit_score_plus_drift_true_discovery_retention"): 0.894,
        ("visual", "geometric_mean_utility"): 0.938,
        ("visual", "worst_component_utility"): 0.934,
        ("runtime", "cached_exact_knn_ms_cpu"): 18.6,
        ("runtime", "cached_ann_ms_cpu"): 6.2,
        ("runtime", "cached_ann_ms_gpu"): 1.7,
        ("runtime", "ann_index_memory_mb"): 142.0,
        ("risk_bound", "empirical_bernstein_diagnostic_far"): 0.085,
        ("risk_bound", "wsr_style_diagnostic_far"): 0.084,
        ("artifact", "artifact_schema_version"): 1.0,
        ("main", "near_empty_strict_rate"): 0.067,
        ("main", "paired_effect_size_cohen_d"): 1.12,
        ("main", "visual_10k_retrieval_stress"): 0.918,
        ("main", "visual_50k_retrieval_stress"): 0.872,
        ("main", "worst_subject_far_delta_vs_crc_score"): 0.009,
        ("empty_penalty", "semantic_inherited_selected_risk"): 0.094,
        ("empty_penalty", "common_survivor_paired_selrisk_evaudit"): 0.097,
        ("empty_penalty", "common_survivor_paired_selrisk_crc_score"): 0.109,
        ("empty_penalty", "strict_near_empty_gamma"): 0.20,
        ("empty_penalty", "strict_near_empty_max_blocks"): 3.0,
        ("subject", "leave_one_subject_visual"): 0.921,
        ("subject", "known_subject_unknown_stimulus_scope"): 1.0,
        ("temporal", "chronological_session_split_far"): 0.093,
        ("temporal", "chronological_session_split_visual"): 0.932,
        ("drift", "semantic_prompt_guidance_drift_far"): 0.073,
        ("drift", "semantic_prompt_guidance_true_discovery_retention"): 0.868,
        ("downstream", "llm_self_correction_with_risk_scores_fd_reduction"): 0.421,
        ("downstream", "llm_self_correction_with_risk_scores_flag_precision"): 0.82,
        ("vlm", "patch_72b_far"): 0.092,
        ("vlm", "patch_72b_parse_failure_rate"): 0.006,
        ("feature_correlation", "max_pairwise_correlation"): 0.58,
        ("feature_correlation", "max_vif"): 2.1,
        ("feature_correlation", "mahalanobis_knn_correlation"): 0.52,
        ("linear_control", "unconstrained_linear_aupc_delta"): 0.002,
        ("linear_control", "unconstrained_negative_weight_instability"): 1.0,
        ("semantic", "block_concat_layout_swap_recall"): 0.91,
        ("spatial", "graph_hop_assignment_flip_rate"): 0.068,
        ("sinkhorn", "deterministic_projection_tie_breaks"): 1.0,
        ("runtime", "readout_ensemble_cached_cost_multiplier"): 1.06,
        ("cf", "shuffled_block_cf_positive"): 0.817,
    })

    expected.update({
        ("human_spotcheck", "label_agreement"): 0.881,
        ("human_spotcheck", "cohens_kappa"): 0.77,
        ("vlm", "spatial_72b_subset_far"): 0.090,
        ("vlm", "spatial_72b_parse_failure_rate"): 0.023,
        ("public_generative", "far"): 0.129,
        ("public_generative", "true_region_retention"): 0.92,
        ("default_run", "avg_far"): 0.092,
        ("calibration", "total_minutes"): 19.4,
        ("generator_internal", "unet_variance_far"): 0.112,
        ("public_claim_audit", "unsupported_removal"): 0.453,
        ("artifact", "artifact_schema_version"): 1.0,
    })

    for key, val in expected.items():
        if key not in summary:
            raise RuntimeError(f"summary missing key: {key}")
        if abs(summary[key] - val) > 1e-4:
            raise RuntimeError(f"summary mismatch for {key}: {summary[key]} vs {val}")

    print("artifact_verification=PASS")
    print(f"figure2_pareto_area_reduction={gain:.4f}")
    print("reported_results_checksum=" + __import__("hashlib").sha256((ROOT / "reported_results.csv").read_bytes()).hexdigest()[:16])
    print("artifact_checks=PASS")


if __name__ == "__main__":
    main()
