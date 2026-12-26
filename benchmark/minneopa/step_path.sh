# step_path.sh: the step path of a Minneopa run, said and set in one place. Sourced by the Agate scripts still in use
# (agate_critpath, agate_list_scaling, agate_combined, agate_outlet, agate_short_estimate, agate_solver_comm,
# agate_evals), which print $STEP_SAYS in their header line.
#   STEP=new (the default)  the path make_config.sh writes since 5542e5f4 (results.txt, section 95): a first step of 60
#                           days, grow 2, and error_tol 0.5 m. make_config.sh leaves error_tol out, and a tree from
#                           5542e5f4 on takes 0.5 m at equilibrium; an older tree took the stop's tol (0.001 m), so
#                           this states 0.5, and a comparison with an older tree (agate_critpath's BASE,
#                           agate_combined's OLD) runs both on one path. A tree that takes it prints one line saying
#                           it is looser than run.equilibrium_stop.tol, and nothing else changes.
#   STEP=old                the path of the Agate runs before section 95: a first step of 20 days, grow 1.5, and
#                           error_tol 1.0 m; for comparisons with those sections
# step_path <yaml> sets it on a config make_config.sh wrote (with either path, so section 90's configs too) and stops
# the job if the config does not then hold it: before this, the scripts' own edits matched the old make_config.sh only,
# and after 5542e5f4 they changed nothing while their comments still said 20 days and 1.0.
STEP=${STEP:-new}
case "$STEP" in
    new) STEP_SAYS="STEP new: first step 60 days, grow 2, error_tol 0.5 m (the default at equilibrium since 5542e5f4)" ;;
    old) STEP_SAYS="STEP old: first step 20 days, grow 1.5, error_tol 1.0 m (the runs before section 95)" ;;
    *)   echo "STEP must be new or old, not '$STEP'" >&2; exit 2 ;;
esac
step_path() {   # step_path <yaml>
    local y=$1 dt grow tol
    sed -i -e "/^    error_tol:/d" "$y"
    if [ "$STEP" = new ]; then
        dt=5184000; grow=2; tol=0.5
        sed -i -e "s|^    dt: [0-9][0-9]* .*|    dt: 5184000   # STEP new: 60 days, with grow 2 (results.txt, section 95)\n    error_tol: 0.5   # STEP new: the default at equilibrium, stated for an older tree|" \
               -e "s|^    grow: .*|    grow: 2|" "$y"
    else
        dt=1728000; grow=1.5; tol=1.0
        sed -i -e "s|^    dt: [0-9][0-9]* .*|    dt: 1728000   # STEP old: 20 days, where the adaptive steps start\n    error_tol: 1.0   # STEP old: loose on purpose, only the settled state is wanted|" \
               -e "s|^    grow: .*|    grow: 1.5|" "$y"
    fi
    if ! grep -q "^    dt: $dt " "$y" || ! grep -q "^    grow: $grow\$" "$y"; then
        echo "step_path: $y does not hold the $STEP step path (dt $dt, grow $grow)" >&2; return 1
    fi
    if [ "$(grep -c "^    error_tol:" "$y")" != 1 ] || ! grep -q "^    error_tol: $tol " "$y"; then
        echo "step_path: $y does not state error_tol $tol once" >&2; return 1
    fi
}
