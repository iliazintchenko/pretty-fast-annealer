// route.c and route_fold.c included again (pfa.c) with other load segments: their names suffixed ROUTE_SUFFIX (_sp
// for pickups, _mt for trips, _cc for the cumulative objective); included again with ROUTE_SP_UNDO to restore the
// names
#ifndef ROUTE_SP_UNDO
#define RS_(x) RS__(x, ROUTE_SUFFIX)
#define RS__(x, s) RS___(x, s)
#define RS___(x, s) x##s
#define DivPool RS_(DivPool)
#define GCtx RS_(GCtx)
#define GSet RS_(GSet)
#define Ins3 RS_(Ins3)
#define LS RS_(LS)
#define RIls RS_(RIls)
#define Route RS_(Route)
#define RxList RS_(RxList)
#define Seg RS_(Seg)
#define ang_of RS_(ang_of)
#define arc_best_ins RS_(arc_best_ins)
#define arc_d RS_(arc_d)
#define arc_e RS_(arc_e)
#define arc_f RS_(arc_f)
#define arc_flip RS_(arc_flip)
#define arc_ins RS_(arc_ins)
#define arc_ins3 RS_(arc_ins3)
#define arc_o RS_(arc_o)
#define arc_orient RS_(arc_orient)
#define arc_reach RS_(arc_reach)
#define arc_swapstar_pair_ RS_(arc_swapstar_pair_)
#define arc_try_ RS_(arc_try_)
#define div_close RS_(div_close)
#define div_near RS_(div_near)
#define div_open RS_(div_open)
#define div_put RS_(div_put)
#define div_slot RS_(div_slot)
#define gf_charge RS_(gf_charge)
#define gf_class RS_(gf_class)
#define gf_d RS_(gf_d)
#define gf_free RS_(gf_free)
#define gf_read RS_(gf_read)
#define gf_terms RS_(gf_terms)
#define hf_ca RS_(hf_ca)
#define hf_cf RS_(hf_cf)
#define hf_cq RS_(hf_cq)
#define dc_dep RS_(dc_dep)
#define dc_cap RS_(dc_cap)
#define dc_dem RS_(dc_dem)
#define dc_nd RS_(dc_nd)
#define ls_dk RS_(ls_dk)
#define ls_ddep RS_(ls_ddep)
#define pfa_route_depots RS_(pfa_route_depots)
#define ils_cost RS_(ils_cost)
#define ils_ref RS_(ils_ref)
#define ils_ruin RS_(ils_ruin)
#define ils_put RS_(ils_put)
#define ipool_offer RS_(ipool_offer)
#define ls_best_ins RS_(ls_best_ins)
#define ls_city RS_(ls_city)
#define ls_close RS_(ls_close)
#define ls_d RS_(ls_d)
#define ls_dpen2 RS_(ls_dpen2)
#define ls_dpen2r RS_(ls_dpen2r)
#define ls_flat RS_(ls_flat)
#define ls_fx RS_(ls_fx)
#define ls_ins3 RS_(ls_ins3)
#define ls_ins3c RS_(ls_ins3c)
#define ls_insert RS_(ls_insert)
#define ls_open RS_(ls_open)
#define ls_pen RS_(ls_pen)
#define ls_penr RS_(ls_penr)
#define ls_promote RS_(ls_promote)
#define ls_relocate RS_(ls_relocate)
#define ls_remove RS_(ls_remove)
#define ls_room RS_(ls_room)
#define ls_retrip RS_(ls_retrip)
#define ls_retype RS_(ls_retype)
#define ls_rst RS_(ls_rst)
#define ls_ot RS_(ls_ot)
#define ls_vex RS_(ls_vex)
#define ls_vt2 RS_(ls_vt2)
#define pfa_route_vehicles RS_(pfa_route_vehicles)
#define vt_T RS_(vt_T)
#define vt_assign RS_(vt_assign)
#define vt_nv RS_(vt_nv)
#define vt_per RS_(vt_per)
#define vt_s RS_(vt_s)
#define ls_route_cost RS_(ls_route_cost)
#define route_gfold_ RS_(route_gfold_)
#define gf_read_ RS_(gf_read_)
#define ls_solve RS_(ls_solve)
#define ls_reset RS_(ls_reset)
#define ls_keep RS_(ls_keep)
#define ls_run RS_(ls_run)
#define ls_run_ RS_(ls_run_)
#define ls_samedep RS_(ls_samedep)
#define ls_swap_blocks RS_(ls_swap_blocks)
#define ls_swapstar RS_(ls_swapstar)
#define ls_swapstar_pair RS_(ls_swapstar_pair)
#define ls_swapstar_pair_ RS_(ls_swapstar_pair_)
#define ls_tail RS_(ls_tail)
#define ls_t RS_(ls_t)
#define ls_total RS_(ls_total)
#define ls_try RS_(ls_try)
#define ls_try_ RS_(ls_try_)
#define ls_update RS_(ls_update)
#define mds_cost RS_(mds_cost)
#define pfa_route_ils RS_(pfa_route_ils)
#define pfa_route_ils_close RS_(pfa_route_ils_close)
#define pfa_route_ils_open RS_(pfa_route_ils_open)
#define pfa_route_loop RS_(pfa_route_loop)
#define pfa_route_ls RS_(pfa_route_ls)
#define pfa_route_split RS_(pfa_route_split)
#define pfa_route_split_md RS_(pfa_route_split_md)
#define pfa_route_types RS_(pfa_route_types)
#define pfa_route_walk RS_(pfa_route_walk)
#define pool_best RS_(pool_best)
#define pool_dist RS_(pool_dist)
#define pool_edges RS_(pool_edges)
#define pool_offer_div RS_(pool_offer_div)
#define pool_ox RS_(pool_ox)
#define route_elim RS_(route_elim)
#define route_gfold RS_(route_gfold)
#define route_srex RS_(route_srex)
#define rx_reinsert RS_(rx_reinsert)
#define sg_add RS_(sg_add)
#define sg_c RS_(sg_c)
#define sg_cat RS_(sg_cat)
#define sg_city RS_(sg_city)
#define sg_join RS_(sg_join)
#define sg_mid RS_(sg_mid)
#define sg_movein RS_(sg_movein)
#else
#undef RS_
#undef RS__
#undef RS___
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
#undef dc_dep
#undef dc_cap
#undef dc_dem
#undef dc_nd
#undef ls_dk
#undef ls_ddep
#undef pfa_route_depots
#undef ils_cost
#undef ils_ref
#undef ils_ruin
#undef ils_put
#undef ipool_offer
#undef ls_best_ins
#undef ls_city
#undef ls_close
#undef ls_d
#undef ls_dpen2
#undef ls_dpen2r
#undef ls_flat
#undef ls_fx
#undef ls_ins3
#undef ls_ins3c
#undef ls_insert
#undef ls_open
#undef ls_pen
#undef ls_penr
#undef ls_promote
#undef ls_relocate
#undef ls_remove
#undef ls_room
#undef ls_retrip
#undef ls_retype
#undef ls_rst
#undef ls_ot
#undef ls_vex
#undef ls_vt2
#undef pfa_route_vehicles
#undef vt_T
#undef vt_assign
#undef vt_nv
#undef vt_per
#undef vt_s
#undef ls_route_cost
#undef route_gfold_
#undef gf_read_
#undef ls_solve
#undef ls_reset
#undef ls_keep
#undef ls_run
#undef ls_run_
#undef ls_samedep
#undef ls_swap_blocks
#undef ls_swapstar
#undef ls_swapstar_pair
#undef ls_swapstar_pair_
#undef ls_tail
#undef ls_t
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
