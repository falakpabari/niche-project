#!/bin/bash
# Download Zenodo 17622242 to the data disk, resumable, verify md5
set -u
D=/mnt/disks/gse311112/niche_transfer/data/zenodo_17622242; mkdir -p "$D"; cd "$D"
curl -s https://zenodo.org/api/records/17622242 | python3 -c "
import sys,json,urllib.parse
for f in json.load(sys.stdin)['files']:
    print(f['key'],f['checksum'].split(':')[1],f['links']['self'],sep='\t')" > manifest.tsv
while IFS=$'\t' read -r key md5 url; do
  echo "$(date) start $key"
  curl -sS -L -C - --retry 10 --retry-delay 5 -o "$key" "$url"
  got=$(md5sum "$key" | cut -d' ' -f1)
  [ "$got" = "$md5" ] && echo "$(date) OK $key" || echo "$(date) MD5 MISMATCH $key $got $md5"
done < manifest.tsv
echo "$(date) ALL DONE"
