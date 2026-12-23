# Security Policy

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

### Supported Versions

Security fixes are applied to the `main` branch and the latest `0.4.x` release.

| Version | Supported |
| :--- | :--- |
| `0.4.x (latest)` / `main` | Yes |
| `< 0.4.0` | No |

### Reporting a Vulnerability

Please **do not** open a public GitHub Issue for security vulnerabilities (such as memory corruption, parser crashes, HTTP request smuggling, SSRF, or auth bypasses).

Instead, report vulnerabilities privately through **GitHub Private Vulnerability Reporting** (*Security → Advisories → Report a vulnerability* on this repository) with:

- A clear description of the issue and affected component:
  - Core, engine & scripts: `src/serve/`, `src/mistral5/`, `src/gguf/`, `scripts/vx_pull.py`, `scripts/vx_mtp_fetch.py`, etc.
  - Vendored parsers & HTTP: `third_party/httplib/`, `third_party/minja/`, `third_party/llama/`.
- Minimal reproduction steps or proof-of-concept payload.
- Build configuration (`vx --version`, compiler, CUDA version, OS).

### Built-In Deployment Security Controls

- **Loopback Protection (`vx serve`)**:
  - When bound to `127.0.0.1` without `--api-key`, defends against DNS rebinding and CSRF.
  - Rejects non-loopback `Host` headers (`403`), cross-origin `Origin` headers (`403`), and non-JSON `POST` `Content-Type` headers (`415`).
- **Non-Loopback Authentication**:
  - Non-loopback interfaces and reverse-proxy deployments require `--api-key <secret>` (or `VX_API_KEY`).
  - Browser apps additionally require an explicit `--cors-allow-origin <origin>`.
- **Parser & Grammar Resource Limits**:
  - `minja` chat templates, `vx_gbnf`, and `vx_json_schema_to_grammar` enforce strict recursion depth, rule/element/visit/copy, and output-size caps.
  - Remote `$ref` fetching is disabled.
- **Integrity-Verified Drafter Downloads**:
  - `scripts/vx_mtp_fetch.py` (`vx fetch-mtp`) verifies all 31 upstream BF16 MTP tensors against pinned SHA-256 digests (`de4b8e4d`).
  - Suppresses Hugging Face tokens on cross-origin redirects.
- **Test Fault-Injection Hooks**:
  - Internal fault-injection environment hooks are compiled out by default (`-DVX_ENABLE_TEST_HOOKS=OFF`).

---

<a id="한국어"></a>

## 한국어

### 지원 버전

보안 패치는 `main` 브랜치와 최신 `0.4.x` 릴리스에 적용됩니다.

### 취약점 제보 방법

메모리 손상, 파서 크래시, HTTP 요청 스머글링, SSRF, 인증 우회 등 보안 취약점은 **공개 GitHub Issue에 올리지 마세요**.

대신 이 저장소의 **GitHub Private Vulnerability Reporting**(*Security → Advisories → Report a vulnerability*)으로 아래 정보와 함께 비공개 제보해 주세요:

- 영향 범위(파일/모듈) 및 문제 설명
- 최소 재현 절차 또는 PoC
- 빌드 정보(`vx --version`, 컴파일러, CUDA 버전)

### 기본 내장 배포 보안 기능

- **루프백 보호 (`vx serve`)**:
  - `--api-key` 없이 `127.0.0.1`에 바인딩되면 DNS 리바인딩과 CSRF를 방지합니다.
  - 비-루프백 `Host`(`403`), 교차 출처 `Origin`(`403`), 비-JSON `POST Content-Type`(`415`)을 차단합니다.
- **외부 바인딩 인증**:
  - 비-루프백 바인딩이나 리버스 프록시 뒤에서는 `--api-key <secret>`(`VX_API_KEY`)이 필요합니다.
  - 브라우저 클라이언트는 `--cors-allow-origin <origin>`을 명시해야 합니다.
- **파서·문법 리소스 상한**:
  - `minja`, `vx_gbnf`, `vx_json_schema_to_grammar`는 재귀 깊이·규칙/원소/복사 예산·출력 크기를 엄격히 제한합니다.
  - 원격 `$ref` 조회를 수행하지 않습니다.
- **무결성 검증 다운로드**:
  - `scripts/vx_mtp_fetch.py`(`vx fetch-mtp`)는 31개 BF16 MTP 텐서의 고정 SHA-256 다이제스트(`de4b8e4d`)를 검증합니다.
  - 교차 출처 리다이렉트 시 인증 토큰을 차단합니다.
- **결함 주입 훅 비활성**:
  - 내부 테스트용 결함 주입 훅은 기본 빌드(`-DVX_ENABLE_TEST_HOOKS=OFF`)에서 컴파일 제외됩니다.
