#!/bin/zsh
# mem_probe.sh <tag> <cmd...>: peaks above the idle baseline while cmd runs:
#   wired, used (= wired + anonymous + compressed, like Activity Monitor "memory used" minus cached files), file-backed; and process phys_footprint
pg=$(vm_stat | awk '/page size/{print $8}')
snap(){ vm_stat | awk -v p=$pg '{gsub("\\.","",$NF)} /wired down/{w=$NF} /Anonymous pages/{a=$NF} /occupied by compressor/{c=$NF} /File-backed pages/{f=$NF}
  END{printf "%.2f %.2f %.2f", w*p/2^30, (w+a+c)*p/2^30, f*p/2^30}'; }
read w0 u0 f0 <<< "$(snap)"; "${@:2}" > ${TMPDIR:-/tmp}/mem_$1.log 2>&1 & P=$!; mw=$w0; mu=$u0; mf=$f0; mp=0
while kill -0 $P 2>/dev/null; do
  read w u f <<< "$(snap)"; (( w > mw )) && mw=$w; (( u > mu )) && mu=$u; (( f > mf )) && mf=$f
  p=$(footprint -p $P 2>/dev/null | awk '/phys_footprint:/{v=$2; if($3=="MB")v/=1024; if($3=="KB")v/=1048576; printf "%.2f", v; exit}')
  [ -n "$p" ] && (( p > mp )) && mp=$p; sleep 1
done
printf "%-10s used +%.1f GB (idle %.1f), wired +%.1f, file-backed +%.1f, process footprint %.1f GB | %s\n" $1 $((mu-u0)) $u0 $((mw-w0)) $((mf-f0)) $mp "$(grep -h -E 'ALL|Error' ${TMPDIR:-/tmp}/mem_$1.log | tail -1)"
