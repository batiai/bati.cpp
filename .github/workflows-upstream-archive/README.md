# upstream 물려받은 워크플로 아카이브

llama.cpp 에서 fork 하며 따라온 CI 워크플로들. **우리(batiai/bati.cpp)에 필요 없어
비활성화**했다 — 파일을 지우지 않고 이 폴더로 옮겨 두어(=Actions 가 인식 안 함)
필요 시 되살릴 수 있게 했다.

## 왜 비활성화했나
- msys/riscv/cann/sycl/openvino/snapdragon 등 우리가 배포하지 않는 플랫폼 빌드
- Winget/Docker 퍼블리시, 이슈 봇 등 upstream 프로젝트 운영용
- `[self-hosted, Linux, NVIDIA]` 류 라벨은 **ggml-org 인프라 라벨**이라 우리 org 러너
  (`[self-hosted, Linux, X64, docker]`)와 매칭되지 않음 → 큐에 방치되거나 스킵됨
- public repo 라 GitHub-hosted 는 무료지만, 1,098 회 실행이 만든 실패/취소 노이즈 제거

## 유지한 것
- `release.yml`, `build.yml` — 릴리스 바이너리(macOS arm64 / Linux x64) 생성.
  bati.cpp v0.3(kimi-k3) 배포에 사용.

## 되살리려면
해당 파일을 `.github/workflows/` 로 옮기면 된다.
