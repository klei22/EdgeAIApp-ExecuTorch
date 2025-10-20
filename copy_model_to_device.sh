#!/usr/bin/env bash
# Copy Llama Model to Android Device (macOS/Linux)
# usage: ./copy_model_to_device.sh [MODEL_SOURCE_DIR]

set -euo pipefail

if [[ -t 1 ]]; then
  GREEN="\033[0;32m"
  YELLOW="\033[0;33m"
  CYAN="\033[0;36m"
  RED="\033[0;31m"
  RESET="\033[0m"
else
  GREEN=""
  YELLOW=""
  CYAN=""
  RED=""
  RESET=""
fi

echo -e "${GREEN}Setting up Llama-3-8b-chat-hf model on Android device${RESET}"
echo -e "${GREEN}=====================================================${RESET}"

declare -r DEFAULT_MODEL_SUBPATH="Llama-3-8b-chat-hf"

# Determine where the model checkpoint lives
MODEL_ROOT="${1:-external_models}"
MODEL_DIR="${MODEL_ROOT%/}/${DEFAULT_MODEL_SUBPATH}"
MODEL_FILE="${MODEL_DIR}/consolidated.00.pth"
TOKENIZER_SOURCE="app/src/main/assets/tokenizer/tokenizer.model"
CONFIG_FILES=(
  "app/src/main/assets/models/${DEFAULT_MODEL_SUBPATH}/params.json"
  "app/src/main/assets/models/${DEFAULT_MODEL_SUBPATH}/checklist.chk"
)
APP_PACKAGE="com.example.edgeai"
APP_DIR="/sdcard/Android/data/${APP_PACKAGE}/files"
MODEL_DEST="${APP_DIR}/models/${DEFAULT_MODEL_SUBPATH}"
TOKENIZER_DEST="${APP_DIR}/tokenizer"

# Ensure adb is available
if ! command -v adb >/dev/null 2>&1; then
  echo -e "${RED}ADB not found. Please install Android SDK Platform Tools and ensure adb is on your PATH.${RESET}" >&2
  exit 1
fi

echo
echo -e "${YELLOW}Checking connected devices...${RESET}"
if ! adb get-state >/dev/null 2>&1; then
  echo -e "${RED}No Android device detected.${RESET}"
  echo -e "${CYAN}Please connect your Android device via USB and enable USB Debugging.${RESET}"
  exit 1
fi

echo -e "${GREEN}Android device connected${RESET}"

echo
echo -e "${YELLOW}Creating directory structure on device...${RESET}"
adb shell "mkdir -p '${MODEL_DEST}' '${TOKENIZER_DEST}'"

echo -e "${GREEN}Directory structure created${RESET}"

if [[ ! -f "${MODEL_FILE}" ]]; then
  echo -e "${RED}Model file not found: ${MODEL_FILE}${RESET}" >&2
  echo -e "${CYAN}Ensure you have exported the model to the 'external_models/${DEFAULT_MODEL_SUBPATH}' directory or pass the directory as an argument.${RESET}"
  exit 1
fi

echo -e "${GREEN}Model file found: ${MODEL_FILE}${RESET}"
FILE_SIZE_BYTES=$(stat -f%z "${MODEL_FILE}" 2>/dev/null || stat -c%s "${MODEL_FILE}")
FILE_SIZE_GB=$(python3 - <<'PY'
import os, sys
size = int(sys.argv[1])
print(f"{size / (1024 ** 3):.2f}")
PY
"${FILE_SIZE_BYTES}")
echo -e "${CYAN}File size: ${FILE_SIZE_GB} GB${RESET}"

echo
echo -e "${YELLOW}Copying model file to device... This may take several minutes.${RESET}"
adb push "${MODEL_FILE}" "${MODEL_DEST}/"
echo -e "${GREEN}Model file copied successfully!${RESET}"

echo
echo -e "${YELLOW}Copying tokenizer files...${RESET}"
if [[ -f "${TOKENIZER_SOURCE}" ]]; then
  adb push "${TOKENIZER_SOURCE}" "${TOKENIZER_DEST}/"
  echo -e "${GREEN}Tokenizer copied successfully!${RESET}"
else
  echo -e "${YELLOW}Tokenizer file not found at ${TOKENIZER_SOURCE}. Skipping.${RESET}"
fi

echo
echo -e "${YELLOW}Copying configuration files...${RESET}"
for config_file in "${CONFIG_FILES[@]}"; do
  if [[ -f "${config_file}" ]]; then
    adb push "${config_file}" "${MODEL_DEST}/"
    echo -e "${GREEN}Copied: $(basename "${config_file}")${RESET}"
  else
    echo -e "${YELLOW}Config file missing: ${config_file}${RESET}"
  fi
done

echo
echo -e "${YELLOW}Verifying files on device...${RESET}"
adb shell "ls -la '${MODEL_DEST}'" || true


echo -e "${YELLOW}Setting file permissions...${RESET}"
adb shell "chmod -R 755 '${APP_DIR}'" || true

echo
echo -e "${GREEN}Setup Complete!${RESET}"
echo -e "${GREEN}==================${RESET}"
echo
echo -e "${CYAN}Your Llama-3-8b-chat-hf model is now ready on your Android device!${RESET}"
echo -e "${CYAN}Next steps:${RESET}"
echo -e "${CYAN}1. Launch the EdgeAI app on your device${RESET}"
echo -e "${CYAN}2. The app will automatically detect the model files${RESET}"
echo -e "${CYAN}3. Test with sample prompts like 'What is baseball?'${RESET}"
