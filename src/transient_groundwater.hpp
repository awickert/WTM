#pragma once

#include "ArrayPack.hpp"
#include "CreateSNES.hpp"
#include "DMDA_array_pack.hpp"

#include <richdem/common/Array2D.hpp>

#include <cstdio>

namespace FanDarcyGroundwater {

int update(Parameters& params, ArrayPack& arp, AppCtx& user_context, DMDA_Array_Pack& dmdapack);

// Assemble the full wtd field on every rank from each rank's owned cells.
// Called once per cycle after the per-report step loop -- the intermediate solves
// only need each rank's own owned wtd, so the full-grid assembly is not needed
// per solve. See benchmark/DISTRIBUTED_ARP_DESIGN.md (Phase 2f, lever #2).
void gather_wtd_to_all(Parameters& params, ArrayPack& arp, AppCtx& user_context, DMDA_Array_Pack& dmdapack);

// Gather the distributed INFILTRATION EXCESS to rank-0 arp.runoff for the next FSM,
// when runoff_ratio_on. See benchmark/DISTRIBUTED_ARP_DESIGN.md (2c).
void gather_infiltration_excess_to_zero(Parameters& params, ArrayPack& arp, AppCtx& user_context,
                                        DMDA_Array_Pack& dmdapack, double dt_scale, bool deliver);

// Whether the implicit sub-surface sink is configured this run (taper 1).
// Whether the direct-to-runoff (exfiltration) removal is configured this run (-wtm_direct_to_runoff).
bool direct_to_runoff_on();
// Whether FSM's per-step wtd change is carried as a next-step recharge source rather than an IC overwrite
// (config `surface_water.routing: continuous`, the DEFAULT since 5feb2c3 -- NOT experimental and NOT
// off). The value is RESOLVED inside update(), and yields to `impulse` where continuous cannot run:
// collection.method: explicit, and infiltration_during_flow: true. Callers before the first solve see the
// static initialiser, not the resolved value -- full_config.yaml is written in that window and reads the
// options database instead (WTM.cpp). See the flag decl in transient_groundwater.cpp.
bool fsm_continuous_on();
// routing: in_solve: what AppCtx::lake_target_vec holds at a cell the lake walk does not follow (the walk writes
// the stored water it sets at every cell it follows, and this everywhere else), and the one test of it.
inline constexpr double NOT_A_LAKE = -1.0e300;
inline bool lake_walk_follows(const double lake_target) { return lake_target > 0.5 * NOT_A_LAKE; }
// WTM_ESTDUMP=<prefix>: a diagnostic file per rank, <prefix>.r<rank>, into which the adaptive estimate and the
// coupling write their terms cell by cell (global indices, so the ranks' files join). nullptr when unset.
std::FILE* estimate_dump();
// WTM_ITERDUMP=<file>: rank 0's diagnostic file of every solver iteration (transient_groundwater.cpp, iterDump), which
// the coupling also writes to. nullptr when unset and on every other rank.
std::FILE* iter_dump();
// Whether the lake-aware active-set skim is on (so the post-solve gather hands its captured exfiltration to FSM).
bool active_set_on();

// Whether extended-soil surface truncation is on (-wtm_extended_soil): routes above-surface water to
// FSM via the sink accumulator, so the cycle loop must gather it just as for the sink.
bool extended_soil_on();

// Whether post-solve surface exfiltration-to-runoff collection is on (-wtm_surface_exfiltration_to_runoff): clamps wtd->0 and routes the exact
// above-surface excess to FSM via the sink accumulator, so the cycle loop must gather it as for the sink.
bool surface_exfiltration_to_runoff_on();

// Whether the demand-identity evaporation taper is on (taper 2). The explicit-recharge sites feed
// just precip when this is set -- the smooth implicit E_eff carries the ET->open-water transition.
bool evap_taper_on();
bool evap_path_on();   // routing: in_solve

// The two ksat smoothing widths as RESOLVED for this run [m]. They are file-scope in
// transient_groundwater.cpp; full_config.yaml has to report the value actually in force, and a
// resolved-config dump that cannot see a setting is exactly the drift parameters.cpp:463 warns about.
double ksat_surface_smoothing_width();
double ksat_soilbottom_smoothing_width();

// Whether the accessibility / extinction-depth clamp is on (taper 3, awickert/WTM#4). Gates taper 2's
// sub-surface deficit so an arid table draws down only within the extinction depth; inert on its own.
bool extinction_on();
// Whether evaporation falls to nothing at evaporation.extinction_depth in the run as resolved, whatever
// tapers.depth_extinction says: the key acts only with the surface_transition taper (see the definition).
bool depth_ramp_applied(const Parameters& params);
bool remove_after_step_on();

// Read the -wtm_evap_taper options (+ wtd_c, s) into the file-static flags. Call early (before the
// initial recharge) so every explicit-recharge site sees a consistent flag. Idempotent.
void read_evap_taper_options(const Parameters& params);

// Emit stderr warnings for surface-water evaporation configurations other than the blessed smooth
// transition (taper 2 + taper 3 both on). Call once on rank 0, after read_evap_taper_options.
void warn_taper_configuration(const Parameters& params);

// Add this cycle's SATURATION EXCESS (saturation_excess_dist, whichever collector produced it) into
// rank-0 arp.runoff so FSM routes it -- the order-preserving replacement for FSM's hard
// wtd>0->runoff handoff. See SURFACE_SINK_DESIGN.md.
void gather_saturation_excess_to_zero(Parameters& params, ArrayPack& arp, AppCtx& user_context,
                                      DMDA_Array_Pack& dmdapack);

}
