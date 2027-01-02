#!/usr/bin/env bash
if ps -eo args | grep -q "^bash /root/gf_full_daemon3.sh"; then echo already; else nohup bash /root/gf_full_daemon3.sh > /dev/null 2>&1 & echo started; fi
sleep 5; ps -eo pid,args | grep "^ *[0-9]* bash /root/gf_full_daemon3.sh"
