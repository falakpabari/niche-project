#!/bin/bash
# Download the public datasets. Every file is listed with its size before it is fetched.
# Any single file over 5 GB is refused unless the script is called with --yes-large.
# Usage: bash scripts/download.sh [--yes-large] [--root DIR] [group ...]
# Groups (default: all): glioblastoma_xenium glioblastoma_labels glioblastoma_scrna panel lung brain cortex breast
# Needs curl, python3, git, GNU tar (extraction), and md5sum or md5.
set -u
LIMIT=5000000000
YES_LARGE=0
ROOT=.
GROUPS_WANTED=()
while [ $# -gt 0 ]; do
  case "$1" in
    --yes-large) YES_LARGE=1 ;;
    --root) ROOT=$2; shift ;;
    -h|--help) sed -n 2,7p "$0"; exit 0 ;;
    *) GROUPS_WANTED+=("$1") ;;
  esac
  shift
done
[ ${#GROUPS_WANTED[@]} -eq 0 ] && GROUPS_WANTED=(glioblastoma_xenium glioblastoma_labels glioblastoma_scrna panel lung brain cortex breast)
mkdir -p "$ROOT"; ROOT=$(cd "$ROOT" && pwd)
DATA=$ROOT/data; ND=$ROOT/notebook_data

human() { python3 -c "import sys; n=float(sys.argv[1]); print('%.2f GB' % (n/1e9) if n >= 1e9 else '%.1f MB' % (n/1e6))" "$1"; }

remote_size() {
  curl -sIL -m 60 "$1" | tr -d '\r' | awk 'tolower($1)=="content-length:" {s=$2} END {print s+0}'
}

md5_of() {
  if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi
}

# fetch URL DEST [SIZE] [MD5]: print the size, refuse files over 5 GB without --yes-large, resume partial files, check md5 when given.
# A refused file sets REFUSED=1 so that the caller skips its extraction.
fetch() {
  local url=$1 dest=$2 size=${3:-} md5=${4:-}
  [ -z "$size" ] && size=$(remote_size "$url")
  echo "fetch  $(human "$size")  $dest  <- $url"
  if [ "$size" -gt "$LIMIT" ] && [ "$YES_LARGE" -ne 1 ]; then
    echo "REFUSED: over 5 GB; rerun with --yes-large to download it"; REFUSED=1; return 0
  fi
  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest" ] && [ "$(wc -c < "$dest")" -eq "$size" ]; then echo "present: $dest"; return 0; fi
  curl -sS -L -C - --retry 10 --retry-delay 5 -o "$dest" "$url" || { echo "FAILED: $url"; REFUSED=1; return 1; }
  if [ -n "$md5" ]; then
    [ "$(md5_of "$dest")" = "$md5" ] && echo "md5 ok: $dest" || { echo "MD5 MISMATCH: $dest"; REFUSED=1; return 1; }
  fi
}

# zenodo RECORD DIR: list the record files, then fetch each one (md5 checked)
zenodo() {
  local rec=$1 dir=$2
  mkdir -p "$dir"
  curl -s "https://zenodo.org/api/records/$rec" | python3 -c "
import sys, json
for f in json.load(sys.stdin)['files']:
    print(f['key'], f['size'], f['checksum'].split(':')[1], f['links']['self'], sep='\t')" > "$dir/manifest.tsv"
  echo "Zenodo $rec: $(wc -l < "$dir/manifest.tsv") files"
  while IFS=$'\t' read -r key size md5 url; do
    REFUSED=0; fetch "$url" "$dir/$key" "$size" "$md5"
  done < "$dir/manifest.tsv"
}

# extract_xenium SECTION ARCHIVE_GLOB: keep only the files the pipeline reads
extract_xenium() {
  local s=$1 zdir=$2 f
  f=$(ls "$zdir"/"$s".tar*gz 2>/dev/null | head -1)
  [ -z "$f" ] && { echo "skip extraction of $s (archive not downloaded)"; return 0; }
  mkdir -p "$DATA/extracted/$s"
  echo "extract $s -> $DATA/extracted/$s"
  if [ "$s" = SNU21 ]; then
    (cd "$DATA/extracted/$s" && tar xzf "$f" --wildcards './SNU21/cells.csv.gz' './SNU21/cell_feature_matrix.h5' './SNU21/gene_panel.json' './SNU21/experiment.xenium')
  else
    (cd "$DATA/extracted/$s" && tar xzf "$f" --wildcards '*outs_10x/cells.csv.gz' '*outs_10x/cell_feature_matrix.h5' '*outs_10x/experiment.xenium' '*outs_10x/gene_panel.json')
  fi
}

group_glioblastoma_xenium() {
  echo "== Glioblastoma Xenium atlas (Zenodo 17622242: S1, S2, S5, S6, SNU21; Zenodo 18029149: S34, SNU33)"
  zenodo 17622242 "$DATA/zenodo_17622242"
  zenodo 18029149 "$DATA/zenodo_18029149"
  for s in S1 S2 S5 S6 SNU21; do extract_xenium "$s" "$DATA/zenodo_17622242"; done
  for s in S34 SNU33; do extract_xenium "$s" "$DATA/zenodo_18029149"; done
}

group_glioblastoma_labels() {
  echo "== Authors' per-cell annotations and source data (Zenodo 21929980)"
  zenodo 21929980 "$DATA/zenodo_21929980"
  if [ -f "$DATA/zenodo_21929980/source_data_files.tar.xz" ]; then
    mkdir -p "$DATA/source_data" && tar xJf "$DATA/zenodo_21929980/source_data_files.tar.xz" -C "$DATA/source_data"
  fi
}

group_glioblastoma_scrna() {
  echo "== Matched scRNA-seq (UCSC Cell Browser multiomic-gbm)"
  local base=https://cells.ucsc.edu/multiomic-gbm/scrna
  for f in features.tsv.gz meta.tsv matrix.mtx.gz; do REFUSED=0; fetch "$base/$f" "$DATA/ucsc_scrna/$f"; done
}

group_panel() {
  echo "== Xenium panel table (TSKGA repository, scRef_xeniumPanel.csv)"
  if [ -d "$DATA/TSKGA" ]; then echo "present: $DATA/TSKGA"; else git clone --depth 1 https://github.com/nameetas/TSKGA.git "$DATA/TSKGA"; fi
}

group_lung() {
  echo "== Lung CosMx SMI NSCLC (s3://nanostring-public-share/SMI-Compressed/, 8 slides plus the Giotto object with the cell labels)"
  local s3=https://nanostring-public-share.s3.us-west-2.amazonaws.com/SMI-Compressed s f
  REFUSED=0; fetch "$s3/All%20SMI%20Giotto%20object.tar.gz" "$ND/nsclc/raw/giotto.tar.gz"
  for s in Lung5_Rep1 Lung5_Rep2 Lung5_Rep3 Lung6 Lung9_Rep1 Lung9_Rep2 Lung12 Lung13; do
    REFUSED=0; fetch "$s3/$s/$s%20SMI%20Flat%20data.tar.gz" "$ND/nsclc/raw/$s.tar.gz"
    if [ "$REFUSED" -eq 0 ]; then
      mkdir -p "$ND/nsclc/raw/$s"
      tar xzf "$ND/nsclc/raw/$s.tar.gz" -C "$ND/nsclc/raw/$s" --exclude='*tx_file*' --exclude='*.tif' --exclude='*.jpg' --exclude='*.png'
    fi
  done
  f="$ND/nsclc/raw/giotto.tar.gz"
  [ -f "$f" ] && { mkdir -p "$ND/nsclc/raw/giotto"; tar xzf "$f" -C "$ND/nsclc/raw/giotto"; }
}

group_brain() {
  echo "== Mouse brain MERFISH (Allen Brain Cell Atlas, Zhuang-ABCA-1 and Zhuang-ABCA-2, release 20230830)"
  local b=https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com a
  for a in 1 2; do
    REFUSED=0; fetch "$b/metadata/Zhuang-ABCA-$a/20230830/views/cell_metadata_with_cluster_annotation.csv" "$ND/brain/raw/ABCA-$a""_cell_metadata_with_cluster_annotation.csv"
    REFUSED=0; fetch "$b/expression_matrices/Zhuang-ABCA-$a/20230830/Zhuang-ABCA-$a-raw.h5ad" "$ND/brain/raw/Zhuang-ABCA-$a-raw.h5ad"
  done
}

group_cortex() {
  echo "== Human cortex MERFISH (SEA-AD, middle temporal gyrus)"
  REFUSED=0; fetch "https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad" "$ND/seaad/data/SEAAD_MTG_MERFISH.2024-12-11.h5ad"
}

group_breast() {
  echo "== Breast cancer (Janesick et al.: 10x Xenium FFPE Rep1 files, GEO GSE243280 labels, GEO GSE243275 scFFPE-seq)"
  local x=https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1 g=https://ftp.ncbi.nlm.nih.gov/geo/samples d=$ND/breast/data
  REFUSED=0; fetch "$x/Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5" "$d/Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5"
  REFUSED=0; fetch "$x/Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz" "$d/Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz"
  REFUSED=0; fetch "$g/GSM7780nnn/GSM7780153/suppl/GSM7780153_Xenium_R1_Fig1-5_supervised.csv.gz" "$d/GSM7780153_Xenium_R1_Fig1-5_supervised.csv.gz"
  REFUSED=0; fetch "$g/GSM7782nnn/GSM7782698/suppl/GSM7782698_count_raw_feature_bc_matrix.h5" "$d/GSM7782698_count_raw_feature_bc_matrix.h5"
}

for g in "${GROUPS_WANTED[@]}"; do
  if declare -F "group_$g" >/dev/null; then "group_$g"; else echo "unknown group: $g"; exit 2; fi
done
echo "download.sh finished"
