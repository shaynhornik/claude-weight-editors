#!/usr/bin/env bash
for p in $(pgrep -f "[s]cripts/eval[.]py|[b]aseline[.]sh"); do kill $p 2>/dev/null; done
sleep 2
pgrep -af "[s]cripts/eval[.]py" || echo none-running
