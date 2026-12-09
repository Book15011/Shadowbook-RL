# Barone & Lillo (2026) — RESULTS / VALUES

Source: arXiv:2606.15715, **v2 PDF (30 Nov 2026)**, 38 pp. Page numbers are PDF pages. Uncertainties are copied as printed: '(x)' is the standard error in parentheses in the source table, '[x]' is the day+address clustered s.e. in Table A3, and '±' is as printed in the Fig.2 caption. Unless noted, standard errors are clustered by start day.
Units: I_tmp and theta are in units of Parkinson daily sigma_D. Permanent impact is in bps, measured from the start midquote. A **negative discount means visible metaorders are cheaper / leave less impact**.
The same data in machine-readable form: bl_values.json (same keys).


## 0. Sample counts after filters

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `n_hidden_metaorders_main` | Hidden metaorders, 30-min gap, >=10 children, <=24h | 4271097 | — | count | Table A5 p.37 (abstract/p.10: ~4.3 million) |
| `n_visible_metaorders_main` | Visible metaorders (native TWAP, >=5 children, <=24h) | 465000 | approximate as printed | count | p.3, p.10 |
| `n_hidden_removed_by_24h_cap` | Hidden metaorders removed by the 24h duration cap | 28904 | — | count | p.10 |
| `share_hidden_removed_by_24h_cap_count` | Share by count removed by 24h cap | 0.007 | — | fraction | p.10 |
| `share_hidden_removed_by_24h_cap_notional` | Share of notional removed by 24h cap | 0.015 | — | fraction | p.10 |
| `n_hidden_gap5` | Hidden metaorders with 5-min gap | 3822299 | — | count | Table A5 p.37 |
| `n_hidden_gap15` | Hidden metaorders with 15-min gap | 4181883 | — | count | Table A5 p.37 |
| `n_hidden_gap60` | Hidden metaorders with 60-min gap | 4320027 | — | count | Table A5 p.37 |
| `n_allfills_runs_fmo_gt_0.8` | All-fills runs with market-order fraction > 0.8 | 3131916 | — | count | Table A6 p.38 |
| `n_common_support_hidden` | Hidden metaorders on H1 common support (Table 1) | 2243704 | — | count | p.15, Table 1 p.16 |
| `n_common_support_visible` | Visible metaorders on H1 common support (Table 1) | 179660 | — | count | p.15, Table 1 p.16 |
| `n_grid_cells_populated` | Populated cells of 25x25 (eta,F) grid | 557 | — | count | p.15 |
| `n_grid_cells_both_positive` | Cells where both groups have positive mean I_tmp | 470 | — | count | p.15 |
| `n_table2_obs` | Observations in Table 2 (permanent impact), eta>=0.0076 | 2660000 | approximate as printed | count | Table 2 p.18 |
| `n_table2_day_clusters` | Day clusters in Table 2 | 225 | — | count | Table 2 p.18 |
| `n_tableA1_hidden_thousands` | Hidden metaorders in Table A1/Table 2 sample | 2481 | — | thousands | Table A1 p.33; Table A2 p.34 |
| `n_tableA1_visible_thousands` | Visible metaorders in Table A1/Table 2 sample | 181 | — | thousands | Table A1 p.33; Table A2 p.34 |
| `n_h3_hidden_adoption` | Hidden metaorders in H3 adoption regression | 2302449 | — | count | Table A4 p.36 (p.19: ~2.3 million) |
| `n_h3_hidden_flow` | Hidden metaorders in H3 concurrent-flow regression | 2134204 | — | count | Table A4 p.36 |
| `n_h4_visible_events` | Visible metaorders in book event study | 183743 | — | count | Table 3 p.22 |
| `n_h4_placebo_events` | Placebo events in book event study | 1837370 | — | count | Table 3 p.22 |
| `n_h4_event_minutes` | Event-minute observations | 181600000.0 | approximate as printed | count | Table 3 p.22 |
| `n_entities_with_metaorder` | Entities with >=1 metaorder | 48398 | — | count | p.24 |
| `n_entities_hidden_only` | Entities with only hidden metaorders | 34774 | — | count | p.24 |
| `n_entities_visible_only` | Entities with only visible metaorders | 6450 | — | count | p.24 |
| `n_entities_both` | Entities with both | 7174 | — | count | p.24 |
| `n_top1pct_addresses_by_count_table2` | Top-1% addresses by number of metaorders (Table 2 sample) | 248 | — | count | App. B p.35 |
| `n_top1pct_addresses_by_value_h3` | Top-1% addresses by traded value (H3 sample) | 206 | — | count | App. B p.35 |
| `fig3_panel_counts_hidden` | Hidden metaorders per Fig.3 panel a..i | [255324, 325399, 624965, 368378, 408917, 384513, 486893, 415227, 176392] | — | count | Fig.3 caption p.14 |
| `fig3_panel_counts_visible` | Visible metaorders per Fig.3 panel a..i | [21152, 8873, 3988, 95454, 56988, 37842, 89382, 33591, 16128] | — | count | Fig.3 caption p.14 |

## 1. Descriptive statistics (not impact)

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `twap_outcome_completed` | Share of TWAPs (trading at least once) run to completion | 0.51 | — | fraction | p.9 |
| `twap_outcome_cancelled` | Share cancelled by trader | 0.34 | — | fraction | p.9 |
| `twap_outcome_protocol_stopped` | Share stopped by protocol | 0.15 | — | fraction | p.9 |
| `twap_5to9_children_share` | TWAPs with 5-9 children among those with >=5 | 0.1 | — | fraction | p.10 |
| `median_Q_hidden` | Median notional, hidden | 8500 | approx ('about 8.5 thousand') | USD | p.10 |
| `median_Q_visible` | Median notional, visible | 9100 | approx | USD | p.10 |
| `p95_Q_hidden` | 95th pct notional, hidden | 256000 | approx | USD | p.10 |
| `p95_Q_visible` | 95th pct notional, visible | 496000 | approx ('near') | USD | p.10 |
| `median_F_hidden` | Median volume-time duration F, hidden | 0.009 | approx | fraction | p.10 |
| `median_F_visible` | Median F, visible | 0.012 | approx | fraction | p.10 |
| `p95_F_hidden` | 95th pct F, hidden | 0.16 | — | fraction | p.10 |
| `p95_F_visible` | 95th pct F, visible | 0.23 | — | fraction | p.10 |
| `median_eta_hidden` | Median participation, hidden | 0.034 | approx | fraction | p.10 |
| `median_eta_visible` | Median participation, visible | 0.0045 | approx | fraction | p.10 |
| `p75_eta_hidden` | 75th pct participation, hidden | 0.2 | approx | fraction | p.10 |
| `p75_eta_visible` | 75th pct participation, visible | 0.053 | approx | fraction | p.10 |
| `median_N_hidden` | Median child count, hidden | 16 | — | count | p.11 |
| `p95_N_hidden` | 95th pct child count, hidden | 73 | — | count | p.11 |
| `median_N_visible` | Median child count, visible | 30 | — | count | p.11 |
| `p95_N_visible` | 95th pct child count, visible | 541 | — | count | p.11 |
| `tail_exp_Q_hidden` | Power-law tail fit p(Q) ~ Q^x, hidden | -1.49 | not stated | exponent | Fig.1a p.11 |
| `tail_exp_Q_visible` | Tail exponent p(Q), visible | -1.43 | not stated | exponent | Fig.1a p.11 |
| `tail_exp_F_hidden` | Tail exponent p(F), hidden | -1.55 | not stated | exponent | Fig.1b p.11 |
| `tail_exp_F_visible` | Tail exponent p(F), visible | -1.4 | not stated | exponent | Fig.1b p.11 |
| `tail_exp_eta_hidden` | Tail exponent p(eta), hidden | -0.76 | not stated | exponent | Fig.1c p.11 |
| `tail_exp_eta_visible` | Tail exponent p(eta), visible | -1.0 | not stated | exponent | Fig.1c p.11 |
| `tail_exp_N_hidden` | Tail exponent p(N), hidden | -2.48 | not stated | exponent | Fig.1d p.11 |
| `tail_exp_N_visible` | Tail exponent p(N), visible | -1.56 | not stated | exponent | Fig.1d p.11 |
| `visible_share_taker_volume` | Share of taker volume executed by visible metaorders | 0.038 | — | fraction | p.19; App. A.3 p.33 |
| `pooled_median_sigma_D` | Pooled median Parkinson daily volatility (common support) | 0.049 | approx ('≃') | fraction (daily) | p.16 |
| `Q_med_h4` | Median executed notional in H4 size interaction | 50000 | approx | USD | p.22 |
| `first_child_delay_median` | Median delay announcement->first child | 1.5 | — | s | p.9 |

## 2. Aggregate temporary-impact laws (I_tmp in units of sigma_D)

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `visible_powerlaw_alpha` | Visible: log10 I = alpha + beta log10 phi; alpha | -0.738 | ±0.005 (type not stated) | log10(sigma_D units) | Fig.2 caption p.12 |
| `visible_powerlaw_beta` | Visible power-law exponent in phi | 0.316 | ±0.002 | exponent | Fig.2 caption p.12 |
| `hidden_arctan_A` | Hidden: log10 I = A arctan(B log10 phi + C) + D; A | 0.238 | ±0.002 | - | Fig.2 caption p.12 |
| `hidden_arctan_B` | Hidden arctan B | 3.304 | ±0.090 | - | Fig.2 caption p.12 |
| `hidden_arctan_C` | Hidden arctan C | 8.012 | ±0.224 | - | Fig.2 caption p.12 |
| `hidden_arctan_D` | Hidden arctan D | -1.419 | ±0.002 | - | Fig.2 caption p.12 |
| `hidden_arctan_R2` | R^2 of hidden arctan fit | 0.964 | — | - | p.12 |
| `pooled_surface_Y` | Pooled I_tmp = Y eta^delta F^gamma1; Y | 0.193 | ±0.004 | sigma_D units | p.13 |
| `pooled_surface_delta` | Pooled participation exponent delta | 0.12 | ±0.003 | exponent | p.13 |
| `pooled_surface_gamma1` | Pooled duration exponent gamma1 | 0.3 | ±0.003 | exponent | p.13 |
| `pooled_surface_R2` | Pooled surface R^2 | 0.89 | — | - | p.13 |
| `sep_fit_hidden_Y` | Separable fit hidden prefactor | 0.206 | ±0.006 | sigma_D units | p.16 |
| `sep_fit_visible_Y` | Separable fit visible prefactor | 0.293 | ±0.012 | sigma_D units | p.16 |
| `sep_fit_hidden_gamma` | Hidden duration (F) exponent | 0.295 | ±0.005 | exponent | p.16 |
| `sep_fit_visible_gamma` | Visible duration (F) exponent | 0.581 | ±0.011 | exponent | p.16 |
| `sep_fit_hidden_delta` | Hidden participation exponent | 0.149 | ±0.005 | exponent | p.16 |
| `sep_fit_visible_delta` | Visible participation exponent | 0.055 | ±0.011 | exponent | p.16 |
| `sep_fit_hidden_R2` | Hidden separable fit R^2 | 0.896 | — | - | p.16 |
| `sep_fit_visible_R2` | Visible separable fit R^2 | 0.869 | — | - | p.16 |

## 3. H1 announcer cost (cell comparison and Eq.1 / Table 1)

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `cells_hidden_gt_visible` | Share of grid cells with hidden I_tmp > visible | 0.83 | — | fraction | p.15 |
| `cells_hidden_gt_visible_bothpos` | Same, among cells with both means positive | 0.81 | — | fraction | p.15 |
| `cells_hidden_gt_visible_weighted` | Same, weighted by smaller group count | 0.91 | — | fraction | p.15 |
| `median_ratio_hidden_visible` | Median cell ratio I_tmp hidden/visible | 2.3 | approx | ratio | p.15 |
| `median_ratio_F_lt_3e-3` | Median ratio for F<3e-3 (hidden exceeds visible in every positive cell) | 5.0 | approx | ratio | p.16 |
| `median_ratio_F_3e-3_3e-2` | Median ratio for 3e-3<=F<3e-2 | 2.9 | approx | ratio | p.16 |
| `median_ratio_F_ge_3e-2` | Median ratio for F>=3e-2 | 1.1 | approx | ratio | p.16 |
| `theta_main` | theta: visible-hidden gap in I_tmp at median profile (winsorized) | -0.0202 | s.e. 0.0009 (clustered by start day) | sigma_D units | p.16, Table 1 |
| `theta_unwinsorized` | theta without winsorization | -0.0204 | not stated | sigma_D units | p.16 |
| `theta_main_bps` | theta in bps at pooled median sigma | -10.0 | s.e. 0.4 (Table A2) | bps | p.16; Table A2 p.34 |
| `theta_prestart_control` | theta adding signed pre-start return | -0.0199 | not stated | sigma_D units | p.16 |
| `theta_prestart_control_bps` | same in bps | -9.8 | approx | bps | p.16 |
| `table1_hidden_logQ` | Table 1 hidden slope log Q | 0.00923 | (0.00038) | sigma_D per log unit | Table 1 p.16 |
| `table1_visible_logQ` | Table 1 visible slope log Q | 0.00789 | (0.00041) | sigma_D per log unit | Table 1 p.16 |
| `table1_hidden_logF` | Hidden slope log F | 0.00415 | (0.00046) | sigma_D per log unit | Table 1 p.16 |
| `table1_visible_logF` | Visible slope log F | 0.00567 | (0.00070) | sigma_D per log unit | Table 1 p.16 |
| `table1_hidden_logeta` | Hidden slope log eta | 0.00282 | (0.00044) | sigma_D per log unit | Table 1 p.16 |
| `table1_visible_logeta` | Visible slope log eta (n.s.) | -0.00027 | (0.00053) | sigma_D per log unit | Table 1 p.16 |
| `table1_hidden_logsigma` | Hidden slope log sigma | -0.01604 | (0.00089) | sigma_D per log unit | Table 1 p.16 |
| `table1_visible_logsigma` | Visible slope log sigma (n.s.) | -0.00035 | (0.00115) | sigma_D per log unit | Table 1 p.16 |

## 4. Execution dynamics (trajectories and schedules)

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `prestart_30min_return_hidden` | Signed 30-min pre-start return, hidden | -9.0 | not stated | bps | p.13 |
| `prestart_30min_return_visible` | Signed 30-min pre-start return, visible | 14.3 | not stated | bps | p.13 |
| `prestart_24h_gap` | Gap measured 24h before start | -0.2 | p = 0.68 | bps | p.13 |
| `gammaV_cells` | Visible path exponent A tau^gammaV per Fig.3 panel a..i | [0.76, 0.78, 0.46, 0.67, 0.69, 0.54, 0.71, 0.72, 0.68] | not stated | exponent | Fig.3 p.14 |
| `hidden_share_first_5pct` | Hidden: volume share in first 1/20 of duration | 0.17 | — | fraction | p.13 |
| `hidden_share_last_5pct` | Hidden: volume share in last 1/20 | 0.18 | — | fraction | p.13 |
| `hidden_rate_2nd_hundredth` | Execution rate in 2nd hundredth | 1.6 | — | x uniform | p.13 |
| `hidden_rate_middle` | Execution rate in the middle | 0.66 | — | x uniform | p.13 |
| `hidden_rate_99th_hundredth` | Execution rate in 99th hundredth | 1.6 | — | x uniform | p.13 |
| `schedule_a_pooled` | Fit v ~ [tau(1-tau)]^-a, pooled a | 0.24 | R2 = 0.97 | exponent | p.13 |
| `schedule_a_short` | a for short orders (T<3.7 min) | 0.3 | not stated | exponent | p.13; Fig.4a |
| `schedule_a_medium` | a for medium orders | 0.27 | not stated | exponent | Fig.4b |
| `schedule_a_long` | a for long orders (T>=23 min) | 0.16 | not stated | exponent | p.13; Fig.4c |
| `schedule_a_range_9cells_long` | a range across cells, long orders | 0.15-0.17 | — | exponent | App. A.1 p.32 |
| `schedule_a_range_9cells_shortmed` | a range across cells, short/medium | 0.22-0.36 | — | exponent | App. A.1 p.32 |
| `implied_rho_pooled` | Implied kernel exponent rho = 1-2a | 0.5 | approx | exponent | App. A.1 p.32 |
| `implied_rho_short_medium` | Implied rho short/medium | 0.4-0.5 | — | exponent | App. A.1 p.32 |
| `implied_rho_long` | Implied rho long | 0.7 | approx | exponent | App. A.1 p.32 |
| `first_trade_share_short` | First trade (tau=0) volume share, short | 0.13 | — | fraction | Fig.4a |
| `first_trade_share_medium` | First trade volume share, medium | 0.08 | — | fraction | Fig.4b |
| `first_trade_share_long` | First trade volume share, long | 0.06 | — | fraction | Fig.4c |
| `last_bar_height_short` | Clipped final bar height, short | 17.3 | — | x uniform | Fig.4a |
| `last_bar_height_medium` | Clipped final bar height, medium | 13.1 | — | x uniform | Fig.4b |
| `last_bar_height_long` | Clipped final bar height, long | 9.2 | — | x uniform | Fig.4c |
| `rate_tau_0.2` | Hidden rate at tau≈0.2 | 0.73 | — | x uniform | App. A.1 p.32 |
| `rate_tau_0.07` | Hidden rate at tau≈0.07 | 0.93 | — | x uniform | App. A.1 p.32 |
| `cells_first_last_share_range` | Per-cell share in first and last 1/20 | 0.14-0.25 | — | fraction | App. A.1 p.32 |
| `pace_90_95_with_vs_against` | Pace at 90-95% of duration, price with vs against order | 1.01 / 1.02 | — | x uniform | App. A.1 p.33 |
| `pace_first_20th_with_vs_against` | Pace in first 1/20 (and last), groups | 2.2 vs 1.9 | — | x uniform | App. A.1 p.33 |
| `visible_announcement_to_first_child_move` | Mid move against order between announcement and first child | 0.1 | approx; average | bps | p.9 |

## 5. H2 permanent impact and decay

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `fig5_visible_completion` | Fig.5 visible signed change at completion (common weights) | 11.3 | 95% bootstrap CI shown graphically | bps | p.17 |
| `fig5_visible_tau4` | Fig.5 visible at tau=4 | 8.4 | graphical CI | bps | p.17 |
| `fig5_hidden_completion` | Fig.5 hidden at completion | 16.4 | graphical CI | bps | p.17 |
| `fig5_hidden_tau4` | Fig.5 hidden at tau=4 | 11.5 | graphical CI | bps | p.17 |
| `retained_share_visible_tau4` | Share of completion impact retained at tau=4, visible | 0.74 | — | fraction | p.17 |
| `retained_share_hidden_tau4` | Share retained at tau=4, hidden | 0.71 | — | fraction | p.17 (70.6% in App. C.2 p.38) |
| `retained_share_diff_tau4` | Visible minus hidden retained share at tau=4 | 3 | s.e. 7 | pp | p.17 (+3.0, s.e. 7.0 in App. C.2) |
| `top50_retained_visible_tau1.5` | Top-50 liquid markets: retained share visible at tau=1.5 | 0.65 | — | fraction | p.18 |
| `top50_retained_hidden_tau1.5` | Top-50 liquid markets: retained share hidden at tau=1.5 | 0.79 | — | fraction | p.18 |
| `top50_retained_diff_tau1.5` | Difference (printed as 13 points) | 13 | s.e. 4 | pp | p.18 |
| `betaV_eq3_tau1.5` | Permanent-impact discount beta_V, Eq.(3), tau=1.5 | -4.8 | s.e. 0.73 (clustered by day) | bps | Table 2 p.18 |
| `betaV_eq3_tau2` | Permanent-impact discount beta_V, Eq.(3), tau=2 | -4.36 | s.e. 0.73 (clustered by day) | bps | Table 2 p.18 |
| `betaV_eq3_tau3` | Permanent-impact discount beta_V, Eq.(3), tau=3 | -4.54 | s.e. 0.87 (clustered by day) | bps | Table 2 p.18 |
| `betaV_eq3_tau4` | Permanent-impact discount beta_V, Eq.(3), tau=4 | -4.4 | s.e. 0.97 (clustered by day) | bps | Table 2 p.18 |
| `betaV_no_sqrtphi_tau1.5` | beta_V without sqrt(phi), tau=1.5 | -2.72 | s.e. 0.67 | bps | Table 2 p.18 |
| `betaV_no_sqrtphi_tau2` | beta_V without sqrt(phi), tau=2 | -2.33 | s.e. 0.68 | bps | Table 2 p.18 |
| `betaV_no_sqrtphi_tau3` | beta_V without sqrt(phi), tau=3 | -2.58 | s.e. 0.84 | bps | Table 2 p.18 |
| `betaV_no_sqrtphi_tau4` | beta_V without sqrt(phi), tau=4 | -2.53 | s.e. 0.95 | bps | Table 2 p.18 |
| `betaV_twoway_t_tau1.5` | t-stat with day+address clustering, tau=1.5 | -1.9 | — | t | p.18; App. B p.35 |
| `betaV_twoway_t_tau4` | t-stat with day+address clustering, tau=4 | -1.7 | — | t | p.18; App. B p.35 |
| `avg_completion_hidden` | Average impact at completion, hidden (Table 2 sample) | 16.4 | — | bps | p.18; Table A1 |
| `avg_completion_visible` | Average impact at completion, visible (Table 2 sample) | 12.2 | — | bps | p.18; Table A1 |
| `avg_perm_tau4_hidden` | Average permanent impact tau=4, hidden | 11.5 | — | bps | p.18; Table A1 |
| `avg_perm_tau4_visible` | Average permanent impact tau=4, visible | 9.3 | — | bps | p.18; Table A1 |
| `betaV_prestart_control_attenuation` | Attenuation of beta_V when adding pre-start return | 5-11% | — | fraction | p.18 |
| `betaV_prestart_control_tau1.5` | beta_V tau=1.5 with pre-start return control | -4.6 | not stated | bps | p.18 |
| `same_hour_diff_completion` | Same market/direction/end-hour groups: visible-hidden at completion | -8 | s.e. 0.7 ('about 8 bps less') | bps | p.18 |
| `same_hour_diff_to_5days` | Same, range from completion to 5 days after | -8 to -10 | s.e. 0.6 to 1.3 | bps | p.18 |
| `entity_fe_betaV_tau1.5` | Entity FE permanent discount tau=1.5 | -6.73 | s.e. 1.44 (p.24 prints -6.7, 1.4) | bps | Table A3 p.35; p.24 |
| `entity_fe_betaV_tau4` | Entity FE permanent discount tau=4 | -6.97 | s.e. 2.41 (p.24 prints -7.0, 2.4) | bps | Table A3 p.35; p.24 |
| `tableA1_short_0p008-0p12` | Table A1 duration=short, participation=0.008-0.12: completion H/V, tau=4 H/V (bps), N H/V (thousands) | {"completion_hidden": 14.0, "completion_visible": 8.8, "perm_tau4_hidden": 11.4, "perm_tau4_visible": 6.5, "n_hidden_k": 338, "n_visible_k": 9} | none reported (raw averages, 1% winsorized) | bps / thousands | Table A1 p.33 |
| `tableA1_short_gt0p12` | Table A1 duration=short, participation=>0.12: completion H/V, tau=4 H/V (bps), N H/V (thousands) | {"completion_hidden": 15.7, "completion_visible": 8.9, "perm_tau4_hidden": 11.8, "perm_tau4_visible": 5.8, "n_hidden_k": 618, "n_visible_k": 4} | none reported (raw averages, 1% winsorized) | bps / thousands | Table A1 p.33 |
| `tableA1_medium_0p008-0p12` | Table A1 duration=medium, participation=0.008-0.12: completion H/V, tau=4 H/V (bps), N H/V (thousands) | {"completion_hidden": 16.3, "completion_visible": 9.4, "perm_tau4_hidden": 10.8, "perm_tau4_visible": 6.9, "n_hidden_k": 428, "n_visible_k": 61} | none reported (raw averages, 1% winsorized) | bps / thousands | Table A1 p.33 |
| `tableA1_medium_gt0p12` | Table A1 duration=medium, participation=>0.12: completion H/V, tau=4 H/V (bps), N H/V (thousands) | {"completion_hidden": 19.1, "completion_visible": 12.9, "perm_tau4_hidden": 13.2, "perm_tau4_visible": 10.0, "n_hidden_k": 401, "n_visible_k": 45} | none reported (raw averages, 1% winsorized) | bps / thousands | Table A1 p.33 |
| `tableA1_long_0p008-0p12` | Table A1 duration=long, participation=0.008-0.12: completion H/V, tau=4 H/V (bps), N H/V (thousands) | {"completion_hidden": 15.5, "completion_visible": 12.2, "perm_tau4_hidden": 10.2, "perm_tau4_visible": 9.9, "n_hidden_k": 471, "n_visible_k": 39} | none reported (raw averages, 1% winsorized) | bps / thousands | Table A1 p.33 |
| `tableA1_long_gt0p12` | Table A1 duration=long, participation=>0.12: completion H/V, tau=4 H/V (bps), N H/V (thousands) | {"completion_hidden": 19.8, "completion_visible": 20.7, "perm_tau4_hidden": 12.5, "perm_tau4_visible": 15.6, "n_hidden_k": 210, "n_visible_k": 22} | none reported (raw averages, 1% winsorized) | bps / thousands | Table A1 p.33 |
| `tableA1_all_all` | Table A1 duration=all, participation=all: completion H/V, tau=4 H/V (bps), N H/V (thousands) | {"completion_hidden": 16.4, "completion_visible": 12.2, "perm_tau4_hidden": 11.5, "perm_tau4_visible": 9.3, "n_hidden_k": 2481, "n_visible_k": 181} | none reported (raw averages, 1% winsorized) | bps / thousands | Table A1 p.33 |
| `allfills_retained_hidden_tau4` | All-fills hidden: retained share at tau=4 | 0.843 | — | fraction | App. C.2 p.38 |
| `allfills_retained_diff_tau4` | All-fills: visible minus hidden retained share | -11.9 | s.e. 7.4 | pp | App. C.2 p.38 |
| `allfills_gap_bps_tau4` | All-fills: gap in bps (Fig.5 style) | -4.41 | s.e. 0.99 | bps | App. C.2 p.38 |
| `main_gap_bps_tau4_fig5style` | Main construction: gap in bps (Fig.5 style) | -3.06 | s.e. 0.97 | bps | App. C.2 p.38 |

## 6. H3 nonannouncer cost

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `illustrative_bound` | Illustrative cost shifted onto nonannouncers | 0.4 | order of magnitude, not an empirical bound | bps | p.19; App. A.3 p.34 |
| `illustrative_bound_3q_informed` | Same if 3/4 of unannounced volume informed | 1.4 | order of magnitude | bps | p.19; App. A.3 |
| `announced_share_3q_informed` | Implied announced share of liquidity demand | 0.14 | — | fraction | App. A.3 p.34 |
| `adoption_completion_per10pp` | Hidden cost at completion per +10pp announced share | 0.2 | s.e. 0.9 (clustered by market); Table A4: +0.24 (0.89) | bps | p.19; Table A4 |
| `adoption_tau4_per10pp` | Permanent impact tau=4 per +10pp announced share | 0.1 | s.e. 1.1 | bps | p.19 |
| `betaVplus` | Same-direction visible flow effect (per unit share), completion | 8.7 | s.e. 0.6 | bps | p.20 |
| `betaHplus` | Same-direction hidden flow effect | 8.0 | s.e. 0.5 | bps | p.20 |
| `betaVplus_minus_betaHplus` | Difference visible-hidden, same direction | 0.8 | s.e. 0.7; Table A4: +0.76 (0.69) | bps | p.20; Table A4 |
| `betaVminus` | Opposite-direction visible (vs omitted opposite hidden) | 0.9 | s.e. 0.7; Table A4: +0.93 (0.73) | bps | p.20; Table A4 |
| `announced_unexecuted_diff` | Difference using announced-but-unexecuted size | 0.9 | s.e. 1.0 | bps | p.20 |
| `tableA4_sum_all` | Side-independent sum, all addresses | 1.69 | s.e. 0.81 (1.0 with day+market clustering, as printed) | bps | Table A4 p.36; p.36 text |
| `tableA4_same_excl_top_value` | Same-dir diff, w/o top1% by value | 5.78 | (1.28) | bps | Table A4 |
| `tableA4_same_excl_top_number` | Same-dir diff, w/o top1% by number | 4.33 | (1.50) | bps | Table A4 |
| `tableA4_opp_excl_top_value` | Opp-dir diff, w/o top1% by value | -8.18 | (1.49) | bps | Table A4 |
| `tableA4_opp_excl_top_number` | Opp-dir diff, w/o top1% by number | -9.17 | (1.66) | bps | Table A4 |
| `tableA4_sum_excl_top_value` | Sum, w/o top1% by value | -2.4 | (1.63) | bps | Table A4 |
| `tableA4_sum_excl_top_number` | Sum, w/o top1% by number | -4.85 | (2.22) | bps | Table A4 |
| `tableA4_adoption_excl_top_value` | Adoption per 10pp, w/o top1% by value | -1.28 | (1.73) | bps | Table A4 |
| `tableA4_adoption_excl_top_number` | Adoption per 10pp, w/o top1% by number | 1.16 | (1.96) | bps | Table A4 |
| `announced_unexec_sum_all` | Sum using announced-unexecuted size, all addresses | 5.1 | s.e. 1.3 | bps | p.36 |
| `announced_unexec_sum_excl_value` | Same w/o top1% by value | -0.4 | s.e. 2.7 | bps | p.36 |
| `announced_unexec_sum_excl_number` | Same w/o top1% by number | 0.3 | s.e. 3.0 | bps | p.36 |

## 7. H4 order book / other traders (Eq.6; Tables 3-4)

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `table3_rel_spread` | Table 3 rel_spread: beta (active), delta (pre-lead), zeta (size) | {"beta": 0.05, "delta": 0.021, "zeta": -0.013} | {"beta_se": 0.016, "delta_se": 0.022, "zeta_se": 0.006} | bps | Table 3 p.22 |
| `table3_imbalance_5spread` | Table 3 imbalance_5spread: beta (active), delta (pre-lead), zeta (size) | {"beta": 0.017, "delta": -0.0063, "zeta": 0.0013} | {"beta_se": 0.0004, "delta_se": 0.0004, "zeta_se": 0.0002} | imbalance units | Table 3 p.22 |
| `table3_depth_5spread` | Table 3 depth_5spread: beta (active), delta (pre-lead), zeta (size) | {"beta": 4221, "delta": -5899, "zeta": 1850} | {"beta_se": 737, "delta_se": 779, "zeta_se": 527} | USD | Table 3 p.22 |
| `table3_sweep_cost_10k` | Table 3 sweep_cost_10k: beta (active), delta (pre-lead), zeta (size) | {"beta": -0.0648, "delta": 0.0841, "zeta": 0.0316} | {"beta_se": 0.0153, "delta_se": 0.0308, "zeta_se": 0.0056} | bps | Table 3 p.22 |
| `imbalance_post_completion_gamma` | Imbalance after completion (gamma) | -0.0083 | s.e. 0.0005 | imbalance units | p.22 |
| `table4_taker_vol_same_log` | Table 4 taker_vol_same_log: beta, delta, zeta | {"beta": -0.058, "delta": 0.174, "zeta": 0.047} | {"beta_se": 0.003, "delta_se": 0.003, "zeta_se": 0.002} | log(1+USD) | Table 4 p.23 |
| `table4_taker_vol_opp_log` | Table 4 taker_vol_opp_log: beta, delta, zeta | {"beta": 0.075, "delta": 0.102, "zeta": 0.062} | {"beta_se": 0.003, "delta_se": 0.003, "zeta_se": 0.002} | log(1+USD) | Table 4 p.23 |
| `table4_taker_share_same` | Table 4 taker_share_same: beta, delta, zeta | {"beta": -0.0139, "delta": 0.0101, "zeta": -0.0017} | {"beta_se": 0.0003, "delta_se": 0.0004, "zeta_se": 0.0002} | share | Table 4 p.23 |
| `table4_hidden_starts_same` | Table 4 hidden_starts_same: beta, delta, zeta | {"beta": -0.07, "delta": 0.045, "zeta": -0.0} | {"beta_se": 0.003, "delta_se": 0.004, "zeta_se": 0.002} | count/min | Table 4 p.23 |
| `table4_hidden_starts_opp` | Table 4 hidden_starts_opp: beta, delta, zeta | {"beta": -0.023, "delta": 0.055, "zeta": 0.015} | {"beta_se": 0.003, "delta_se": 0.004, "zeta_se": 0.002} | count/min | Table 4 p.23 |
| `taker_share_same_baseline` | Baseline same-direction share of other traders' taker volume | 0.509 | — | share | p.23 |
| `prewindow_taker_vol_increase` | Other taker volume in last 10 min vs preceding 20 | 11-19% higher | — | % | p.23 |
| `hidden_starts_same_drop` | Fewer hidden starts in visible's direction | 9-11% | — | % | p.23 |
| `hidden_starts_prewindow_mean` | Pre-window mean hidden starts per minute (both sides) | 0.62 | — | per minute | Table 4 note p.23 |
| `frontrun_first_child_mid_move` | Mid move before first child net of 10-s trend | 0.06 | approx; no s.e. printed | bps | p.23 |

## 8. Robustness tables (cost discount in bps at sample median sigma; permanent discount bps)

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `tableA2_main` | Table A2 row: main | {"cost_discount_bps": -10.0, "perm_tau1.5": -4.8, "perm_tau4": -4.4} | {"cost_se": 0.4, "perm_tau1.5_se": 0.73, "perm_tau4_se": 0.97, "clustering": "day"} | bps | Table A2 p.34 (N thousands hidden/visible: T1 2,244 / 180; T2 2,481 / 181) |
| `tableA2_transaction_prices` | Table A2 row: transaction_prices | {"cost_discount_bps": -9.2, "perm_tau1.5": -5.53, "perm_tau4": -5.17} | {"cost_se": 0.4, "perm_tau1.5_se": 0.73, "perm_tau4_se": 0.97, "clustering": "day"} | bps | Table A2 p.34 (N thousands hidden/visible: T1 2,244 / 180; T2 2,481 / 181) |
| `tableA2_prev_24h_normalization` | Table A2 row: prev_24h_normalization | {"cost_discount_bps": -10.8, "perm_tau1.5": -5.02, "perm_tau4": -4.8} | {"cost_se": 0.4, "perm_tau1.5_se": 0.71, "perm_tau4_se": 0.95, "clustering": "day"} | bps | Table A2 p.34 (N thousands hidden/visible: T1 2,217 / 179; T2 2,463 / 181) |
| `tableA2_without_near_liquidations` | Table A2 row: without_near_liquidations | {"cost_discount_bps": -9.9, "perm_tau1.5": -4.67, "perm_tau4": -4.24} | {"cost_se": 0.4, "perm_tau1.5_se": 0.79, "perm_tau4_se": 1.03, "clustering": "day"} | bps | Table A2 p.34 (N thousands hidden/visible: T1 2,241 / 180; T2 2,478 / 181) |
| `tableA2_min10_children_both` | Table A2 row: min10_children_both | {"cost_discount_bps": -10.8, "perm_tau1.5": -4.8, "perm_tau4": -4.5} | {"cost_se": 0.4, "perm_tau1.5_se": 0.76, "perm_tau4_se": 1.01, "clustering": "day"} | bps | Table A2 p.34 (N thousands hidden/visible: T1 2,199 / 164; T2 2,481 / 164) |
| `tableA2_onchain_status_all_visible` | Table A2 row: onchain_status_all_visible | {"cost_discount_bps": -14.0, "perm_tau1.5": -10.02, "perm_tau4": -10.5} | {"cost_se": 0.6, "perm_tau1.5_se": 0.87, "perm_tau4_se": 1.35, "clustering": "day"} | bps | Table A2 p.34 (N thousands hidden/visible: T1 838 / 67; T2 973 / 72) |
| `tableA2_onchain_status_completed_visible` | Table A2 row: onchain_status_completed_visible | {"cost_discount_bps": -15.2, "perm_tau1.5": -10.33, "perm_tau4": -10.02} | {"cost_se": 0.6, "perm_tau1.5_se": 0.84, "perm_tau4_se": 1.35, "clustering": "day"} | bps | Table A2 p.34 (N thousands hidden/visible: T1 792 / 48; T2 973 / 54) |
| `tableA2_onchain_status_announced_controls` | Table A2 row: onchain_status_announced_controls | {"cost_discount_bps": -14.5, "perm_tau1.5": -10.06, "perm_tau4": -9.91} | {"cost_se": 0.6, "perm_tau1.5_se": 0.87, "perm_tau4_se": 1.36, "clustering": "day"} | bps | Table A2 p.34 (N thousands hidden/visible: T1 837 / 67; T2 973 / 72) |
| `tableA3_per_metaorder_main` | Table A3 row: per_metaorder_main | {"cost_discount_bps": -10.0, "perm_tau1.5": -4.8, "perm_tau4": -4.4} | {"se_day": [0.4, 0.73, 0.97], "se_day_address": [4.1, 2.52, 2.52]} | bps | Table A3 p.35 |
| `tableA3_one_weight_per_address` | Table A3 row: one_weight_per_address | {"cost_discount_bps": -7.0, "perm_tau1.5": -4.12, "perm_tau4": -3.62} | {"se_day": [1.0, 1.87, 3.06], "se_day_address": [1.1, 1.88, 3.07]} | bps | Table A3 p.35 |
| `tableA3_address_fe` | Table A3 row: address_fe | {"cost_discount_bps": -4.1, "perm_tau1.5": -6.89, "perm_tau4": -8.02} | {"se_day": [1.1, 1.57, 2.55], "se_day_address": [3.1, 2.92, 3.23]} | bps | Table A3 p.35 |
| `tableA3_entity_fe` | Table A3 row: entity_fe | {"cost_discount_bps": -9.8, "perm_tau1.5": -6.73, "perm_tau4": -6.97} | {"se_day": [1.0, 1.44, 2.41], "se_day_address": [null, null, null]} | bps | Table A3 p.35 |
| `tableA3_excl_top1pct_count_per_metaorder` | Table A3 row: excl_top1pct_count_per_metaorder | {"cost_discount_bps": -2.2, "perm_tau1.5": -1.87, "perm_tau4": -2.12} | {"se_day": [0.6, 0.65, 1.02], "se_day_address": [1.3, 1.08, 1.31]} | bps | Table A3 p.35 |
| `tableA3_excl_top1pct_count_per_address` | Table A3 row: excl_top1pct_count_per_address | {"cost_discount_bps": -6.2, "perm_tau1.5": -4.05, "perm_tau4": -3.51} | {"se_day": [1.3, 1.9, 3.09], "se_day_address": [1.3, 1.91, 3.1]} | bps | Table A3 p.35 |
| `tableA3_excl_top1pct_count_address_fe` | Table A3 row: excl_top1pct_count_address_fe | {"cost_discount_bps": -6.4, "perm_tau1.5": -11.08, "perm_tau4": -11.97} | {"se_day": [1.0, 1.59, 2.85], "se_day_address": [1.9, 2.31, 3.24]} | bps | Table A3 p.35 |
| `tableA3_only_top1pct_count` | Table A3 row: only_top1pct_count | {"cost_discount_bps": -11.9, "perm_tau1.5": -6.77, "perm_tau4": -5.72} | {"se_day": [0.6, 1.05, 1.49], "se_day_address": [4.8, 3.49, 3.47]} | bps | Table A3 p.35 |
| `tableA3_excl_top1pct_value` | Table A3 row: excl_top1pct_value | {"cost_discount_bps": -10.5, "perm_tau1.5": -5.39, "perm_tau4": -4.87} | {"se_day": [0.8, 0.62, 1.02], "se_day_address": [null, null, null]} | bps | Table A3 p.35 |
| `tableA3_excl_vaults` | Table A3 row: excl_vaults | {"cost_discount_bps": -18.2, "perm_tau1.5": -8.79, "perm_tau4": -8.28} | {"se_day": [0.5, 0.72, 0.99], "se_day_address": [null, null, null]} | bps | Table A3 p.35 |
| `tableA3_excl_vaults_and_liquidations` | Table A3 row: excl_vaults_and_liquidations | {"cost_discount_bps": -18.1, "perm_tau1.5": -8.72, "perm_tau4": -8.21} | {"se_day": [0.5, 0.73, 1.0], "se_day_address": [null, null, null]} | bps | Table A3 p.35 |
| `tableA3_main_cost_t_twoway` | Cost discount t-stat with day+address clustering | -2.4 | — | t | App. B p.35 |
| `tableA5_gap5min` | Table A5 gap 5 min (theta in sigma_D units; perm in bps) | {"n_hidden": 3822299, "mid_theta": -0.0173, "mid_perm_tau1.5": -3.26, "mid_perm_tau4": -3.12, "tx_theta": -0.0155, "tx_perm_tau1.5": -3.54, "tx_perm_tau4": -3.66} | {"mid_theta_se": 0.0007, "mid_perm_tau1.5_se": 0.62, "mid_perm_tau4_se": 0.84, "tx_theta_se": 0.0006, "tx_perm_tau1.5_se": 0.61, "tx_perm_tau4_se": 0.82, "clustering": "day"} | sigma_D units / bps | Table A5 p.37 |
| `tableA5_gap15min` | Table A5 gap 15 min (theta in sigma_D units; perm in bps) | {"n_hidden": 4181883, "mid_theta": -0.0171, "mid_perm_tau1.5": -3.63, "mid_perm_tau4": -3.44, "tx_theta": -0.015, "tx_perm_tau1.5": -4.0, "tx_perm_tau4": -4.03} | {"mid_theta_se": 0.0008, "mid_perm_tau1.5_se": 0.68, "mid_perm_tau4_se": 0.92, "tx_theta_se": 0.0008, "tx_perm_tau1.5_se": 0.67, "tx_perm_tau4_se": 0.89, "clustering": "day"} | sigma_D units / bps | Table A5 p.37 |
| `tableA5_gap30min` | Table A5 gap 30 min (theta in sigma_D units; perm in bps) | {"n_hidden": 4271097, "mid_theta": -0.0202, "mid_perm_tau1.5": -4.8, "mid_perm_tau4": -4.4, "tx_theta": -0.0178, "tx_perm_tau1.5": -5.24, "tx_perm_tau4": -5.08} | {"mid_theta_se": 0.0009, "mid_perm_tau1.5_se": 0.73, "mid_perm_tau4_se": 0.97, "tx_theta_se": 0.0009, "tx_perm_tau1.5_se": 0.7, "tx_perm_tau4_se": 0.93, "clustering": "day"} | sigma_D units / bps | Table A5 p.37 |
| `tableA5_gap60min` | Table A5 gap 60 min (theta in sigma_D units; perm in bps) | {"n_hidden": 4320027, "mid_theta": -0.0225, "mid_perm_tau1.5": -5.63, "mid_perm_tau4": -5.13, "tx_theta": -0.0199, "tx_perm_tau1.5": -6.1, "tx_perm_tau4": -5.86} | {"mid_theta_se": 0.0009, "mid_perm_tau1.5_se": 0.76, "mid_perm_tau4_se": 1.03, "tx_theta_se": 0.0009, "tx_perm_tau1.5_se": 0.73, "tx_perm_tau4_se": 0.97, "clustering": "day"} | sigma_D units / bps | Table A5 p.37 |
| `tableA6_allfills` | Table A6 all fills f_mo>0.8 | {"n_hidden": 3131916, "mid_theta": -0.0202, "mid_perm_tau1.5": -3.56, "mid_perm_tau4": -4.08, "tx_theta": -0.0195, "tx_perm_tau1.5": -5.0, "tx_perm_tau4": -5.85} | {"mid_theta_se": 0.0008, "mid_perm_tau1.5_se": 0.68, "mid_perm_tau4_se": 0.98, "tx_theta_se": 0.0008, "tx_perm_tau1.5_se": 0.65, "tx_perm_tau4_se": 0.93, "clustering": "day"} | sigma_D units / bps | Table A6 p.38 |
| `allfills_limit_notional_share` | Limit-order share of notional in f_mo>0.8 runs | 0.028 | — | fraction | App. C.2 p.37 |
| `allfills_runs_with_limit_fill` | Share of runs with >=1 limit fill | 0.39 | — | fraction | App. C.2 p.37 |
| `hidden_with_samedir_maker_fill` | Hidden metaorders with same-direction maker fill during execution | 0.403 | — | fraction | App. C.2 p.37 |
| `top40_passive_share` | Top-40 addresses' share of same-direction passive USD | 0.65 | approx | fraction | App. C.2 p.37 |
| `main_in_allfills_run` | Share of main hidden metaorders inside an f_mo>0.8 run | 0.6 | 'about three fifths' | fraction | App. C.2 p.37 |

## 9. Selection, predictability, interrupted TWAPs

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `auc_market_share` | Out-of-sample AUC, market visible share | 0.674 | — | AUC | p.24 |
| `auc_plus_book` | AUC adding book state | 0.685 | — | AUC | p.24 |
| `auc_address_history` | AUC address's own visible share | 0.998 | — | AUC | p.24 |
| `share_orders_single_mode_address` | Orders from addresses that always use one mode | 0.866 | — | fraction | p.24 |
| `share_orders_single_mode_entity` | Same at entity level | 0.854 | — | fraction | p.24 |
| `hidden_from_never_visible_entities` | Hidden metaorders from entities that never announce | 0.93 | — | fraction | p.24 |
| `visible_from_visible_only_entities` | Visible metaorders from visible-only entities | 0.17 | — | fraction | p.24 |
| `announce_prob_per_doubling` | Change in announce probability when notional doubles (within entity) | -0.06 | approx ('about six percentage points') | probability | p.24 |
| `visible_share_of_orders_typical_day` | Visible share of all orders on a typical day | 0.1 | approx | fraction | p.24 |
| `top1pct_share_hidden` | Top-1% addresses (by count) share of hidden metaorders | 0.86 | — | fraction | App. B p.35 |
| `top1pct_share_visible` | Top-1% share of visible metaorders | 0.26 | — | fraction | App. B p.35 |
| `hlp_share_hidden` | HLP vault strategies' share of hidden metaorders | 0.16 | — | fraction | App. B p.35 |
| `top1pct_value_h3_share_value` | Top-1% by value (H3) share of value | 0.85 | — | fraction | App. B p.35 |
| `top1pct_value_h3_share_count` | Top-1% by value (H3) share of metaorders | 0.67 | — | fraction | App. B p.35 |
| `prauc_baseline` | Visible-start prediction PR-AUC, market+hour baseline | 0.31 | base rate 0.020 | PR-AUC | App. A.5 p.34 |
| `prauc_with_state` | PR-AUC with market state | 0.42 | — | PR-AUC | App. A.5 p.34 |
| `prauc_drop_book_vars` | PR-AUC change removing spread/depth/imbalance | -0.0001 | 95% interval [-0.0002, 0.0001] | PR-AUC | App. A.5 p.35 |
| `prauc_hidden_starts` | Hidden-start PR-AUC baseline -> with state | 0.43 -> 0.55 | — | PR-AUC | App. A.5 p.35 |
| `cancelled_fraction_of_plan` | Cancelled programs stop after about this fraction of planned size | 0.2 | 'about a fifth' | fraction | App. D p.38 |
| `cancellations_by_frequent_cancellers` | Share of cancellations by addresses with >=10 cancellations | 0.91 | — | fraction | App. D p.38 |
| `cancel_adverse_move` | Adverse move before cancel vs completed at same point | 2.5 | s.e. 0.6 | bps | App. D p.38 |
| `cancelled_keep_cost_advantage` | Share of completed TWAPs' cost advantage kept by cancelled | 0.67 | 'about two thirds' | fraction | App. D p.38 |
| `cancelled_vs_completed_perm_tau4` | Permanent impact tau=4, cancelled minus completed | 0.3 | s.e. 2.2 | bps | App. D p.38 |
| `cancel_retrace_1min` | Midquote retracement in first minute after cancellation | 0.45 | s.e. 0.10 | bps | App. D p.38 |
| `completed_last_child_retrace_1min` | Same after last child of completed TWAP | 0.02 | s.e. 0.07 | bps | App. D p.38 |
| `cancel_retrace_large_remainder` | Retracement when cancelled remainder >0.1% of daily volume | 1.6 | s.e. 0.3 | bps | App. D p.38 |

## 10. Market context

| key | quantity | value | uncertainty | units | source |
|---|---|---|---|---|---|
| `hl_volume_vs_binance` | Hyperliquid volume vs Binance perps (USD 17.0T) | 0.11 | approx | fraction | p.25 |
| `hl_volume_vs_big3` | Vs Binance+Bybit+OKX (USD 30.1T) | 0.06 | approx | fraction | p.25 |
| `hl_avg_open_interest` | Average open interest (one side) | 4400000000.0 | — | USD | p.26 |
| `hl_oi_vs_big3` | OI relative to three CEXs | 0.095 | approx | fraction | p.26 |

## Inconsistencies / notes

- Title: arXiv abstract page title omits 'Liquidity,' which the v2 PDF title includes (abstract page appears to carry an older title).
- Visible impact at completion: Fig.5 text (p.17) gives 11.3 bps and 8.4 bps at tau=4, whereas p.18 / Table A1 give 12.2 and 9.3. Hidden is 16.4 and 11.5 in both. Likely explanation: Fig.5 uses common cell weights for the two groups, while Table A1 'All' is a raw average. The paper does not reconcile them explicitly.
- Retained share at tau=4: 74% vs 71% (p.17). App. C.2 gives 70.6% for hidden, consistent.
- Same-direction flow difference: p.20 prints 8.7 - 8.0 = '0.8'. Table A4 gives +0.76, so 0.7 vs 0.8 is a rounding artefact.
- Transaction-price cost discount: Table A2 gives -9.2 bps ('same metaorders'), while Table A5/A6 give theta = -0.0178 for transaction prices ('all metaorders'). At the pooled median sigma of 0.049 that would be about -8.7 bps. The two samples are labelled differently, so this is not necessarily inconsistent.
- Table 3: 183,743 visible events with 10 placebos each would give 1,837,430 placebos, but 1,837,370 are printed (60 fewer). The difference is minor and unexplained.
- Fig.3 panel counts sum to 3,446,008 hidden and 363,398 visible, below the 4.27M / 465k totals. The trajectory-sample restrictions behind this are not stated.
- Fig.2 caption gives ± uncertainties for the fit parameters without saying what kind they are (s.e. presumed). No R^2 is printed for the visible power-law fit.
- Within-trader permanent discount: the introduction (p.3) says 'about 7 bps'. Entity FE gives -6.73/-6.97 and address FE gives -6.89/-8.02 (Table A3), so the statement is consistent with the entity FE.
- Abstract/intro headline figures ('about 10 bps', 'roughly 5 bps') are rounded summaries of theta = -10.0 bps and beta_V between -4.36 and -4.80.
- Tercile cut-off for participation: 0.0076 in the text and Fig.3, printed as 0.008 in Table A1 (rounding).
