#!/usr/bin/env bash
# Download the official Mask3D checkpoints into outputs/models/mask3d/ (gitignored) and verify their sha256.
# Usage (repo root): bash envs/mask3d/fetch.sh [id ...]   (default: all ids below). See envs/mask3d/CHECKPOINTS.md.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${PCH_MASK3D_CKPT_DIR:-$REPO/outputs/models/mask3d}"
BASE=https://omnomnom.vision.rwth-aachen.de/data/mask3d/checkpoints
declare -A URL SHA
URL[scannet200_val]=$BASE/scannet200/scannet200_val.ckpt
SHA[scannet200_val]=6a0c4347616a27348bed32ff1ae225cab0087e0a0148f36d1023ca2d46f82534
URL[scannet_val]=$BASE/scannet/scannet_val.ckpt
SHA[scannet_val]=8cfbe6331479635e05fde73613b413898c392b1ef3cbfdcf9f916bc8490d3822
URL[s3dis_area1]=$BASE/s3dis/from_scratch/area1_from_scratch.ckpt
SHA[s3dis_area1]=1c4fd69821feb3edbd382928bd4130bea7dde20b6bbf473da537a321c3d807a9
URL[s3dis_area2]=$BASE/s3dis/from_scratch/area2_from_scratch.ckpt
SHA[s3dis_area2]=1823cf73a2cc2a720c2d74bbf92ba09f67b5ac94c0451a8d3fed355bf29a450c
URL[s3dis_area3]=$BASE/s3dis/from_scratch/area3_from_scratch.ckpt
SHA[s3dis_area3]=0a87efb581ca11bc6c5eb67ec0a6461c15f48e7a21148f1c81a5431229b9296c
URL[s3dis_area4]=$BASE/s3dis/from_scratch/area4_from_scratch.ckpt
SHA[s3dis_area4]=e00d28d19c211af9df08d064e15f9b6aedcb57566637ba741aa5b0461fd26763
URL[s3dis_area5]=$BASE/s3dis/from_scratch/area5_from_scratch.ckpt
SHA[s3dis_area5]=2ea1423a22586d9d631b3d6d960e1a80bda634d32cf5423bc3dfe58af37e0e19
URL[s3dis_area6]=$BASE/s3dis/from_scratch/area6_from_scratch.ckpt
SHA[s3dis_area6]=3a2ab497b9b0fcdf7cf14e3345759d30b1a44f2f19b6daf07c511e0bc3d04748

ids=("$@")
[ ${#ids[@]} -gt 0 ] || ids=(scannet200_val scannet_val s3dis_area5 s3dis_area1 s3dis_area2 s3dis_area3 s3dis_area4 s3dis_area6)
mkdir -p "$DEST"
for id in "${ids[@]}"; do
  f="$DEST/$id.ckpt"
  if [ ! -f "$f" ]; then
    echo "downloading $id"
    curl -sS --fail -o "$f.part" "${URL[$id]}" && mv "$f.part" "$f"
  fi
  echo "${SHA[$id]}  $f" | sha256sum -c -
done
