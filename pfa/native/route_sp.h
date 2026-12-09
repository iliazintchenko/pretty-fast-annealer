// route.c and route_fold.c included a second time (pfa.c) with load segments for pickups: their names suffixed _sp;
// included again with ROUTE_SP_UNDO to restore the names
#ifndef ROUTE_SP_UNDO
#define DivPool DivPool_sp
#define GCtx GCtx_sp
#define GSet GSet_sp
#define Ins3 Ins3_sp
#define LS LS_sp
#define RIls RIls_sp
#define Route Route_sp
#define RxList RxList_sp
#define Seg Seg_sp
#define ang_of ang_of_sp
#define arc_best_ins arc_best_ins_sp
#define arc_d arc_d_sp
#define arc_e arc_e_sp
#define arc_f arc_f_sp
#define arc_flip arc_flip_sp
#define arc_ins arc_ins_sp
#define arc_ins3 arc_ins3_sp
#define arc_o arc_o_sp
#define arc_orient arc_orient_sp
#define arc_reach arc_reach_sp
#define arc_swapstar_pair_ arc_swapstar_pair__sp
#define arc_try_ arc_try__sp
#define div_close div_close_sp
#define div_near div_near_sp
#define div_open div_open_sp
#define div_put div_put_sp
#define div_slot div_slot_sp
#define gf_charge gf_charge_sp
#define gf_class gf_class_sp
#define gf_d gf_d_sp
#define gf_free gf_free_sp
#define gf_read gf_read_sp
#define gf_terms gf_terms_sp
#define hf_ca hf_ca_sp
#define hf_cf hf_cf_sp
#define hf_cq hf_cq_sp
#define ils_cost ils_cost_sp
#define ipool_offer ipool_offer_sp
#define ls_best_ins ls_best_ins_sp
#define ls_checked ls_checked_sp
#define ls_city ls_city_sp
#define ls_close ls_close_sp
#define ls_d ls_d_sp
#define ls_dpen2 ls_dpen2_sp
#define ls_dpen2r ls_dpen2r_sp
#define ls_fx ls_fx_sp
#define ls_ins3 ls_ins3_sp
#define ls_ins3c ls_ins3c_sp
#define ls_insert ls_insert_sp
#define ls_open ls_open_sp
#define ls_oracle ls_oracle_sp
#define ls_oracle_check ls_oracle_check_sp
#define ls_pen ls_pen_sp
#define ls_penr ls_penr_sp
#define ls_promote ls_promote_sp
#define ls_relocate ls_relocate_sp
#define ls_remove ls_remove_sp
#define ls_retype ls_retype_sp
#define ls_route_cost ls_route_cost_sp
#define ls_run ls_run_sp
#define ls_run_ ls_run__sp
#define ls_samedep ls_samedep_sp
#define ls_swap_blocks ls_swap_blocks_sp
#define ls_swapstar ls_swapstar_sp
#define ls_swapstar_pair ls_swapstar_pair_sp
#define ls_swapstar_pair_ ls_swapstar_pair__sp
#define ls_tail ls_tail_sp
#define ls_total ls_total_sp
#define ls_try ls_try_sp
#define ls_try_ ls_try__sp
#define ls_update ls_update_sp
#define mds_cost mds_cost_sp
#define pfa_route_ils pfa_route_ils_sp
#define pfa_route_ils_close pfa_route_ils_close_sp
#define pfa_route_ils_open pfa_route_ils_open_sp
#define pfa_route_loop pfa_route_loop_sp
#define pfa_route_ls pfa_route_ls_sp
#define pfa_route_split pfa_route_split_sp
#define pfa_route_split_md pfa_route_split_md_sp
#define pfa_route_types pfa_route_types_sp
#define pfa_route_walk pfa_route_walk_sp
#define pool_best pool_best_sp
#define pool_dist pool_dist_sp
#define pool_edges pool_edges_sp
#define pool_offer pool_offer_sp
#define pool_offer_div pool_offer_div_sp
#define pool_ox pool_ox_sp
#define route_elim route_elim_sp
#define route_gfold route_gfold_sp
#define route_srex route_srex_sp
#define rx_reinsert rx_reinsert_sp
#define sg_add sg_add_sp
#define sg_c sg_c_sp
#define sg_cat sg_cat_sp
#define sg_city sg_city_sp
#define sg_join sg_join_sp
#define sg_mid sg_mid_sp
#define sg_movein sg_movein_sp
#else
#undef DivPool
#undef GCtx
#undef GSet
#undef Ins3
#undef LS
#undef RIls
#undef Route
#undef RxList
#undef Seg
#undef ang_of
#undef arc_best_ins
#undef arc_d
#undef arc_e
#undef arc_f
#undef arc_flip
#undef arc_ins
#undef arc_ins3
#undef arc_o
#undef arc_orient
#undef arc_reach
#undef arc_swapstar_pair_
#undef arc_try_
#undef div_close
#undef div_near
#undef div_open
#undef div_put
#undef div_slot
#undef gf_charge
#undef gf_class
#undef gf_d
#undef gf_free
#undef gf_read
#undef gf_terms
#undef hf_ca
#undef hf_cf
#undef hf_cq
#undef ils_cost
#undef ipool_offer
#undef ls_best_ins
#undef ls_checked
#undef ls_city
#undef ls_close
#undef ls_d
#undef ls_dpen2
#undef ls_dpen2r
#undef ls_fx
#undef ls_ins3
#undef ls_ins3c
#undef ls_insert
#undef ls_open
#undef ls_oracle
#undef ls_oracle_check
#undef ls_pen
#undef ls_penr
#undef ls_promote
#undef ls_relocate
#undef ls_remove
#undef ls_retype
#undef ls_route_cost
#undef ls_run
#undef ls_run_
#undef ls_samedep
#undef ls_swap_blocks
#undef ls_swapstar
#undef ls_swapstar_pair
#undef ls_swapstar_pair_
#undef ls_tail
#undef ls_total
#undef ls_try
#undef ls_try_
#undef ls_update
#undef mds_cost
#undef pfa_route_ils
#undef pfa_route_ils_close
#undef pfa_route_ils_open
#undef pfa_route_loop
#undef pfa_route_ls
#undef pfa_route_split
#undef pfa_route_split_md
#undef pfa_route_types
#undef pfa_route_walk
#undef pool_best
#undef pool_dist
#undef pool_edges
#undef pool_offer
#undef pool_offer_div
#undef pool_ox
#undef route_elim
#undef route_gfold
#undef route_srex
#undef rx_reinsert
#undef sg_add
#undef sg_c
#undef sg_cat
#undef sg_city
#undef sg_join
#undef sg_mid
#undef sg_movein
#endif
