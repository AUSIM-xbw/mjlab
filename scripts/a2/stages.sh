# Run from the experiment worktree after sourcing env.sh.
set -eo pipefail
wait_job(){
 local job
 for job in "$@";do
   while [[ "$(systemctl --user show "${A2_SERVICE_PREFIX:?set A2_SERVICE_PREFIX}-$job.service" -p SubState --value)" == running ]];do sleep 8;done
   systemctl --user is-active --quiet "${A2_SERVICE_PREFIX:?set A2_SERVICE_PREFIX}-$job.service"
   [[ $(systemctl --user show "${A2_SERVICE_PREFIX:?set A2_SERVICE_PREFIX}-$job.service" -p ExecMainStatus --value) == 0 ]]
 done
}
case "$1" in
  first)
    wait_job l1a2 l1a1 l1h50
    pyt -m a2.score L1 A2 A1
    pyt -m a2.score L1 A2 H50
    pyt -m a2.score L1 A1 H50
    ;;
  second)
    wait_job first
    pyt -m a2.bench "$2" L2
    pyt -m a2.bench "$2" L2 B2B3B4 152
    pyt -m a2.bench "$2" L2 B1 10
    ;;
  scoring)
    wait_job "l2${2,,}" "l2${3,,}"
    pyt -m a2.score L2 "$2" "$3"
    ;;
  post)
    wait_job pilot metrics
    pyt -m pilot06.pairs
    pyt -m pilot06.limits
    pyt -m pilot06.aggregate
    ;;
  actions)
    wait_job pilot
    pyt -m pilot06.actions --workers 6
    ;;
  audit)
    wait_job post
    pyt -m p01.audit
    pyt -m p01.prepare
    ;;
esac
