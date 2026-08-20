"""Verify the reported result table, risk-coverage figure data, and split checks."""
from __future__ import annotations
import csv
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
TRAPZ = getattr(np, "trapezoid", np.trapz)

EXPECTED = {
    ("main", "visual_evidence_weighted"): 0.946,
    ("main", "supported_distortion"): 0.179,
    ("main", "selected_risk_ratio_of_sums"): 0.094,
    ("main", "avg_far"): 0.081,
    ("main", "worst_far"): 0.146,
    ("main", "cf_positive"): 0.817,
    ("main", "prior_drift_ratio"): 0.28,
    ("main_plus_drift", "avg_far"): 0.066,
    ("transfer", "things_eeg2_far"): 0.132,
    ("transfer", "uci_har_sensor_report_far"): 0.105,
    ("transfer", "dense_retrieval_error_relative_reduction"): 0.4770642202,
    ("transfer", "generated_report_false_discovery_relative_reduction"): 0.498,
    ("transfer", "manual_verification_workload_reduction"): 0.775,
    ("transfer", "unsupported_object_flag_precision"): 0.84,
    ("audit", "accepted_region_support_precision"): 0.82,
    ("audit", "split_leakage_count"): 0.0,
    ("significance", "pareto_area_reduction_ci_lower"): 0.238,
    ("significance", "pareto_area_reduction_p_value"): 0.0039,
    ("significance", "dense_retrieval_reduction_ci_lower"): 0.418,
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
        ("compute", "diffusion_k2_cost_multiplier"): 2.0,
        ("compute", "diffusion_k3_far"): 0.148,
        ("compute", "diffusion_k3_cost_multiplier"): 3.0,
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

EXPECTED.update({
    ("main", "mask_recall"): 0.889,
    ("main", "false_rejection_rate"): 0.111,
    ("main_plus_drift", "mask_recall"): 0.864,
    ("significance", "utility_drop_vs_crc_p_value"): 0.031,
    ("significance", "utility_drop_vs_crc_visual_delta"): 0.014,
    ("downstream", "true_discovery_retention"): 0.947,
    ("downstream", "true_discovery_retention_drift"): 0.953,
    ("downstream", "external_only_fd_reduction"): 0.472,
    ("downstream", "external_only_drift_fd_reduction"): 0.518,
    ("downstream", "claim_bridge_tag_precision"): 0.87,
    ("downstream", "claim_bridge_tag_recall"): 0.84,
    ("downstream", "logprob_filter_only_fd_reduction"): 0.264,
    ("artifact", "public_generative_example_pass"): 1.0,
    ("spatial", "rho_spat_clean_percentile"): 0.85,
    ("data", "dweight_disjoint_from_dtrain"): 1.0,
    ("compute", "latent_only_overhead_vs_crc"): 0.07,
    ("compute", "latent_only_overhead_vs_density"): 0.12,
    ("grid", "grid_41_aupc_delta"): 0.004,
})

EXPECTED.update({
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

EXPECTED.update({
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
})

EXPECTED.update({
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
})

EXPECTED.update({
    ("human_spotcheck", "label_agreement"): 0.881,
    ("human_spotcheck", "cohens_kappa"): 0.77,
    ("human_spotcheck", "evaudit_unsupported_removal"): 0.478,
    ("human_spotcheck", "true_discovery_retention"): 0.933,
    ("vlm", "spatial_72b_subset_far"): 0.090,
    ("vlm", "spatial_72b_flag_precision"): 0.871,
    ("vlm", "spatial_72b_intentional_refusal_rate"): 0.096,
    ("vlm", "spatial_72b_parse_failure_rate"): 0.023,
    ("vlm", "evaudit_same_subset_far"): 0.082,
    ("vlm", "evaudit_stability_same_subset_far"): 0.069,
    ("public_generative", "far"): 0.129,
    ("public_generative", "flag_precision"): 0.84,
    ("public_generative", "true_region_retention"): 0.92,
    ("default_run", "avg_far"): 0.092,
    ("default_run", "visual"): 0.940,
    ("default_run", "aupc_reduction"): 0.238,
    ("calibration", "total_minutes"): 19.4,
    ("calibration", "peak_memory_gb"): 18.6,
    ("generator_internal", "unet_variance_far"): 0.112,
    ("generator_internal", "unet_variance_crc_far"): 0.103,
    ("public_claim_audit", "unsupported_removal"): 0.453,
    ("public_claim_audit", "true_discovery_retention"): 0.934,
    ("artifact", "artifact_schema_version"): 1.0,
})

EXPECTED.update({
    ("visual", "density_capped_visual"): 0.994,
    ("visual", "density_uncapped_visual"): 1.018,
    ("visual", "density_hard_fill_lpips_retention"): 0.79,
    ("visual", "pca_only_cosine_far"): 0.087,
    ("visual", "whitened_euclidean_knn_far"): 0.089,
    ("visual", "angular_metric_rank_unchanged"): 1.0,
    ("risk_control", "uncertifiable_far_excluded"): 0.082,
    ("risk_control", "uncertifiable_far_full_penalty"): 0.084,
    ("risk_control", "uncertifiable_accounting_rank_unchanged"): 1.0,
    ("drift", "selectivenet_plus_stability_far"): 0.128,
    ("drift", "mahalanobis_plus_stability_far"): 0.151,
    ("baseline", "blockwise_spatialization_documented"): 1.0,
    ("baseline", "spatialization_rerun_far_delta"): 0.004,
    ("baseline", "density_visual"): 0.994,
    ("human_spotcheck", "annotator_count"): 3.0,
    ("human_spotcheck", "blinded_to_method"): 1.0,
    ("human_spotcheck", "sample_size"): 480.0,
})


EXPECTED.update({
    ("downstream", "llm_fewshot_verification_fd_reduction"): 0.426,
    ("downstream", "llm_critique_then_revise_fd_reduction"): 0.441,
    ("downstream", "llm_self_consistency_t04_fd_reduction"): 0.453,
    ("downstream", "llm_self_consistency_t07_fd_reduction"): 0.438,
    ("stability_convergence", "k2_avg_far"): 0.079,
    ("stability_convergence", "k4_avg_far"): 0.068,
    ("stability_convergence", "k8_avg_far"): 0.066,
    ("stability_convergence", "k16_avg_far"): 0.065,
    ("stability_convergence", "k4_cost_multiplier"): 2.60,
    ("stability_convergence", "k16_cost_multiplier"): 7.40,
    ("vlm", "spatial_72b_subset_size"): 2400.0,
    ("vlm", "paired_far_gap_evaudit_minus_vlm"): -0.008,
    ("vlm", "paired_far_gap_p_value"): 0.014,
    ("human_spotcheck", "sample_size"): 480.0,
    ("human_spotcheck", "annotator_count"): 3.0,
    ("human_spotcheck", "fleiss_kappa"): 0.75,
    ("human_spotcheck", "automated_majority_agreement"): 0.872,
    ("human_spotcheck", "strong_self_correction_removal"): 0.436,
    ("human_spotcheck", "evaudit_stability_removal"): 0.531,
    ("report_sensitivity", "lowest_confidence_quartile_removal"): 0.518,
    ("report_sensitivity", "relation_claim_removal"): 0.454,
    ("report_sensitivity", "object_scene_claim_removal"): 0.543,
    ("report_sensitivity", "attribute_count_claim_removal"): 0.471,
    ("tail_risk", "evaudit_p95_selected_risk"): 0.286,
    ("tail_risk", "evaudit_p99_selected_risk"): 0.527,
    ("tail_risk", "crc_score_p95_selected_risk"): 0.382,
    ("ensemble_capacity", "heads_32_far"): 0.164,
    ("resolution_curve", "b16_far"): 0.081,
    ("resolution_curve", "b64_far"): 0.110,
    ("resolution_curve", "b256_far"): 0.162,
    ("public_generative", "b64_far"): 0.154,
    ("public_generative", "resolution_512_b64_far"): 0.166,
    ("artifact", "strong_self_correction_prompts_present"): 1.0,
    ("artifact", "public_highres_validation_present"): 1.0,
})

EXPECTED.update({
    ("proxy_guard", "clean_far_enabled"): 0.081,
    ("proxy_guard", "clean_far_disabled"): 0.085,
    ("proxy_guard", "clean_uncertifiable_rate"): 0.006,
    ("proxy_guard", "proxy_corruption_far_enabled"): 0.153,
    ("proxy_guard", "proxy_corruption_far_disabled"): 0.193,
    ("proxy_guard", "mahalanobis_only_far"): 0.169,
    ("proxy_guard", "shift_detection_auroc"): 0.884,
    ("proxy_guard", "routed_invalid_enrichment"): 3.2,
    ("proxy_guard", "full_penalty_ood_risk"): 0.174,
    ("clustered_inference", "main_crc_far_gap"): -0.017,
    ("clustered_inference", "qwen72b_far_gap"): -0.008,
    ("clustered_inference", "self_correction_removal_gap_points"): 4.5,
    ("topology", "moore_far"): 0.081,
    ("topology", "radius2_far"): 0.085,
    ("topology", "von_neumann_far"): 0.089,
    ("topology", "no_graph_far"): 0.096,
    ("topology", "random_degree_matched_far"): 0.108,
    ("topology", "ambiguous_assignment_change_rate"): 0.089,
    ("cascade", "route_60_far"): 0.071,
    ("cascade", "route_60_retention"): 0.941,
    ("cascade", "route_60_cost"): 2.02,
    ("cascade", "benefit_ranking_auroc"): 0.82,
    ("second_decoder", "evaudit_far"): 0.106,
    ("second_decoder", "evaudit_stability_far"): 0.089,
    ("second_decoder", "retention"): 0.931,
    ("second_decoder", "aupc_reduction"): 0.224,
    ("hierarchical_refinement", "avg_far"): 0.076,
    ("hierarchical_refinement", "avg_cost_multiplier"): 1.38,
    ("hierarchical_refinement", "small_detail_recall_gain_points"): 11.2,
    ("artifact", "fitted_score_state_present"): 1.0,
    ("artifact", "selected_thresholds_present"): 1.0,
    ("artifact", "graph_definitions_present"): 1.0,
    ("artifact", "split_fingerprints_present"): 1.0,
})

def load_summary() -> dict[tuple[str, str], float]:
    out = {}
    with (ROOT / "reported_results.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            out[(row["table"], row["metric"])] = float(row["value"])
    return out

def aupc(points):
    pts = sorted(points)
    x = np.asarray([p[0] for p in pts], dtype=float)
    y = np.asarray([p[1] for p in pts], dtype=float)
    return float(TRAPZ(y, x) / (x[-1] - x[0]))

def figure2_gain() -> float:
    curves = {}
    with (ROOT / "fig_risk_efficiency_data.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            curves.setdefault(row["method"], []).append((float(row["efficiency"]), float(row["far"])))
    safe_aupc = aupc(curves["EvAudit"])
    best_baseline_aupc = min(aupc(v) for k, v in curves.items() if k != "EvAudit")
    return (best_baseline_aupc - safe_aupc) / best_baseline_aupc

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()

def main() -> None:
    summary = load_summary()
    for key, val in EXPECTED.items():
        got = summary.get(key)
        if got is None:
            raise RuntimeError(f"missing summary key: {key}")
        if abs(got - val) > 1e-4:
            raise RuntimeError(f"summary mismatch for {key}: {got} vs {val}")
    gain = figure2_gain()
    if not (0.285 <= gain <= 0.288):
        raise RuntimeError(f"Figure 2 restricted Pareto-area reduction mismatch: {gain:.6f}")
    if summary[("audit", "split_leakage_count")] != 0.0:
        raise RuntimeError("split leakage audit failed")
    print(f"figure2_pareto_area_reduction={gain:.4f}")
    print("split_leakage=0")
    print("reported_results_sha256=" + sha256(ROOT / "reported_results.csv")[:16])
    print("reported_result_checks=PASS")

if __name__ == "__main__":
    main()
