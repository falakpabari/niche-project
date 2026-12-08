#!/bin/bash
# Stream the other NSCLC flat archives, keeping the count, metadata and FOV files only (about 0.2 GB per sample kept).
OUT=$1; cd $OUT; S3=https://nanostring-public-share.s3.us-west-2.amazonaws.com/SMI-Compressed
for s in Lung5_Rep1 Lung5_Rep2 Lung5_Rep3 Lung6 Lung9_Rep2 Lung12 Lung13; do
  mkdir -p $s; t0=$(date +%s)
  curl -s -f -L --retry 3 "$S3/$s/$s%20SMI%20Flat%20data.tar.gz" | tar -xz -C $s --exclude='*tx_file*' --exclude='*.tif' --exclude='*.jpg' --exclude='*.png' 2>>tar_err_$s.log
  echo "$s exit $? $(( $(date +%s) - t0 ))s $(du -sh $s | cut -f1)"; find $s -name '*.csv' | head -5
done; echo REST_DONE
