#!/bin/bash
set -e

TARGET_DIR="data"
FILE_URL="https://huggingface.co/datasets/dqj5182/haco-data/resolve/main/demo/data/base_data.tar.gz"
ARCHIVE_NAME="$TARGET_DIR/base_data.tar.gz"

mkdir -p "$TARGET_DIR"

echo "Downloading base_data.tar.gz..."
wget -c "$FILE_URL" -O "$ARCHIVE_NAME"

echo "Decompressing into $TARGET_DIR..."
tar -xvzf "$ARCHIVE_NAME" -C "$TARGET_DIR"

echo "Removing archive..."
rm "$ARCHIVE_NAME"

HAND_MODEL_DIR="$TARGET_DIR/hand_models"
HAND_MODEL_URL="https://huggingface.co/datasets/dqj5182/haco-data/resolve/main/demo/data/hand_models"
mkdir -p "$HAND_MODEL_DIR"
 for model in gnm anny mhr soma; do
  wget -q "$HAND_MODEL_URL/${model}_neutral.npz" -O "$HAND_MODEL_DIR/${model}_neutral.npz"
done

echo "Done. Extracted to $TARGET_DIR"