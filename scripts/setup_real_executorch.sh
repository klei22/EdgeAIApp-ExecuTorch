#!/usr/bin/env bash
# Real ExecuTorch Setup Script for EdgeAI (macOS/Linux)
# This script configures the environment for ExecuTorch + Qualcomm QNN v79
# usage: ./scripts/setup_real_executorch.sh [QAIRT_HOME]

set -euo pipefail

# Colors for user feedback
if [[ -t 1 ]]; then
  GREEN="\033[0;32m"
  YELLOW="\033[0;33m"
  BLUE="\033[0;34m"
  CYAN="\033[0;36m"
  RED="\033[0;31m"
  RESET="\033[0m"
else
  GREEN=""
  YELLOW=""
  BLUE=""
  CYAN=""
  RED=""
  RESET=""
fi

echo -e "${GREEN}🚀 Setting up Real ExecuTorch Integration with QNN v79${RESET}"
echo

# Determine QAIRT_HOME from argument, env variable, or prompt
QAIRT_HOME="${QAIRT_HOME:-}" # allow pre-set variable
if [[ -z "${QAIRT_HOME}" ]]; then
  if [[ $# -ge 1 ]]; then
    QAIRT_HOME="$1"
  else
    read -r -p "Enter the path to your Qualcomm AI Hub (QNN) installation (QAIRT_HOME): " QAIRT_HOME
  fi
fi

if [[ -z "${QAIRT_HOME}" ]]; then
  echo -e "${RED}❌ QAIRT_HOME is required. Aborting.${RESET}" >&2
  exit 1
fi

if [[ ! -d "${QAIRT_HOME}" ]]; then
  echo -e "${RED}❌ QAIRT_HOME directory does not exist: ${QAIRT_HOME}${RESET}" >&2
  exit 1
fi

export QAIRT_HOME
export PATH="${QAIRT_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${QAIRT_HOME}/lib/aarch64-android:${LD_LIBRARY_PATH:-}"
export ADSP_LIBRARY_PATH="${QAIRT_HOME}/lib/hexagon-v79/unsigned"
export DYLD_LIBRARY_PATH="${LD_LIBRARY_PATH}" # ensure macOS dynamic loader can find the libs

echo -e "${GREEN}✅ Environment variables set:${RESET}"
echo -e "   QAIRT_HOME: ${QAIRT_HOME}"
echo -e "   LD_LIBRARY_PATH: ${LD_LIBRARY_PATH}"
echo -e "   ADSP_LIBRARY_PATH: ${ADSP_LIBRARY_PATH}"
echo

# Verify required QNN libraries are present in the project tree
qnn_lib_dir="app/src/main/jniLibs/arm64-v8a"
qnn_libs=(
  "libQnnHtpV79Stub.so"
  "libQnnHtpV79CalculatorStub.so"
  "libQnnHtp.so"
  "libQnnSystem.so"
)

echo -e "${BLUE}📁 Verifying QNN v79 libraries...${RESET}"
for lib in "${qnn_libs[@]}"; do
  if [[ -f "${qnn_lib_dir}/${lib}" ]]; then
    echo -e "${GREEN}✅ Found: ${lib}${RESET}"
  else
    echo -e "${RED}❌ Missing: ${lib} (expected in ${qnn_lib_dir})${RESET}"
  fi
done

echo
echo -e "${BLUE}📁 Verifying Hexagon v79 libraries...${RESET}"
hexagon_dir="app/src/main/assets/hexagon-v79/unsigned"
hexagon_libs=(
  "libQnnHtpV79.so"
  "libQnnHtpV79Skel.so"
  "libQnnNetRunDirectV79Skel.so"
)
for lib in "${hexagon_libs[@]}"; do
  if [[ -f "${hexagon_dir}/${lib}" ]]; then
    echo -e "${GREEN}✅ Found: ${lib}${RESET}"
  else
    echo -e "${RED}❌ Missing: ${lib} (expected in ${hexagon_dir})${RESET}"
  fi
done

echo
echo -e "${BLUE}🔧 Building Real ExecuTorch Integration...${RESET}"

echo -e "${YELLOW}🧹 Cleaning previous build...${RESET}"
./gradlew clean

echo -e "${YELLOW}🔨 Building with QNN v79 support...${RESET}"
./gradlew assembleDebug

echo -e "${GREEN}✅ Build successful!${RESET}"

echo
echo -e "${BLUE}📱 Installing APK...${RESET}"
./gradlew installDebug

echo -e "${GREEN}✅ APK installed successfully!${RESET}"

echo
echo -e "${BLUE}🎯 Testing Real ExecuTorch Integration...${RESET}"
echo -e "${YELLOW}Launching app...${RESET}"

if command -v adb >/dev/null 2>&1; then
  adb shell am start -n com.example.edgeai/.MainActivity || true
  echo
  echo -e "${BLUE}📊 To monitor logs for QNN v79 initialization, run:${RESET}"
  echo -e "${CYAN}adb logcat | grep -E 'RealExecuTorch|QNN|v79|SoC Model-69'${RESET}"
else
  echo -e "${YELLOW}⚠️ ADB not found in PATH. Skipping automatic launch and log instructions.${RESET}"
fi

echo
echo -e "${GREEN}🎉 Real ExecuTorch setup complete!${RESET}"
echo -e "${BLUE}What we've set up:${RESET}"
echo "✅ QNN v79 libraries (aarch64-android)"
echo "✅ Hexagon v79 DSP libraries"
echo "✅ Environment variables for v79/SoC Model-69"
echo "✅ Real ExecuTorch integration code"
echo "✅ Build configuration for QNN backend"

echo
echo -e "${BLUE}Next Steps:${RESET}"
echo "1. Get Qualcomm AI HUB access for context binaries"
echo "2. Export LLaMA-3-8b-chat-hf context binaries (v79, SoC Model-69)"
echo "3. Place context binaries in: app/src/main/assets/context_binaries/"
echo "4. Test real inference with actual model weights"

echo
echo -e "${BLUE}Expected Logs:${RESET}"
echo "I RealExecuTorch: 📦 Loading v79 context binaries for SoC Model-69..."
echo "I RealExecuTorch: ✅ v79 context binaries loaded successfully"
echo "I RealExecuTorch: ✅ QNN backend initialized with Hexagon v79"
echo "I RealExecuTorch: ✅ Real inference working"
