#!/bin/bash
# Download the HPWREN FIgLib per-sequence tarballs (open access, credit
# https://www.hpwren.ucsd.edu/ required). Resumable; skips complete files.
BASE=https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar
DEST=F:/Ayash/FIgLib/tar
cd "$DEST" || exit 1
n=0
while read -r f; do
  n=$((n+1))
  if [ -f "$f.done" ]; then continue; fi
  curl -sL -A "Mozilla/5.0" -C - --retry 5 --retry-delay 10 -o "$f" "$BASE/$f" && touch "$f.done" && echo "[$n] $f $(stat -c %s "$f")"
done < ../tar_list.txt
echo "ALL DONE $(ls *.done | wc -l)"
