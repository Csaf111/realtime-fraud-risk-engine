# CI/CD

## Branches

| Branch | Role | What runs on push |
|---|---|---|
| `v1` | Default / integration. Feature PRs merge here | **CI** |
| `staging` | Pre-production. Updated only by promotion PR from `v1` | **CD → staging** |
| `prod` | Production. Updated only by promotion PR from `staging` | **CD → production** + GitHub release |

Pull requests into any of the three run CI.

## Workflows

### `ci.yml`: quality gate
1. **Lint & type-check**: `ruff check`, `ruff format --check`, `mypy`.
2. **Tests**: pytest on Python 3.11 / 3.12 / 3.13. Coverage gate ≥ 85%. Coverage and JUnit
   reports are uploaded as artifacts.
3. **Dependency audit**: `pip-audit` (report-only for now).
4. **Training pipeline**: trains the baseline on synthetic data, then loads it into the
   engine and checks a known-fraud transaction is blocked.
5. **Docker**: builds the image, runs it, checks it runs as non-root, and smoke-tests it
   in rules-only mode and again with the trained model mounted.

### `cd.yml`: build, publish, deploy
1. Calls `ci.yml` as a gate. Nothing ships unless CI passes.
2. Builds and pushes to GitHub Container Registry:
   - staging: `ghcr.io/csaf111/realtime-fraud-risk-engine:staging`, `:staging-<sha>`
   - prod: `:prod`, `:prod-<sha>`, `:latest`, `:v<version>`
3. **Deploy** job runs in a GitHub *environment* (`staging` or `production`) and hands the
   decision to [`scripts/deploy.sh`](../scripts/deploy.sh), which never reports a no-op as a
   deployment. Its outcome is one of:

   | Environment configuration | Outcome | Run |
   |---|---|---|
   | No `DEPLOY_WEBHOOK_URL`, `DEPLOY_REQUIRED` unset or `false` | `publish-only`: warning annotation and a "publish only, NOT deployed" summary; smoke test skipped because nothing was deployed | green |
   | No `DEPLOY_WEBHOOK_URL`, `DEPLOY_REQUIRED=true` | no outcome, "no deploy target" error | **fails** |
   | `DEPLOY_WEBHOOK_URL` set but `APP_URL` missing | refused **before** deploying: it could not be health-checked | **fails** (exit 2) |
   | Webhook not `https://`, `APP_URL` not `http(s)://`, or `DEPLOY_REQUIRED` not `true`/`false` | invalid configuration, nothing deployed | **fails** (exit 2) |
   | Webhook + `APP_URL` | POSTs `{"image": "<ref@digest>", "environment": ..., "sha": ...}`; outcome `deployed`; the **post-deploy smoke test must then pass** | green only if the smoke test passes |
   | Webhook returns an error or times out | "deploy webhook failed" | **fails** |

   The webhook URL is treated as a secret (deploy hooks embed their token): it reaches curl
   only as a config file on stdin, never on its command line, and neither the URL nor curl's
   error text (which can name the host) is printed. The release notes on prod record the
   outcome, so a release cut from a publish-only run says so.
   Before the smoke test scores anything it waits for the deployed commit to be serving
   (next section).
4. **Release** (prod only): creates a GitHub release tagged `v<version>-build.<run>`
   that points at the image digest.

### `promote.yml`: one-click promotion
Run it from **Actions → Promote → Run workflow** and pick `staging` or `prod`. It opens
the PR `v1 → staging` or `staging → prod`.

## Deployed-revision verification

Deploy hooks are usually asynchronous: they return `200` while the host is still pulling and
starting the new image, so for a while `APP_URL` reaches the previous revision, which would
pass every smoke check ([#102](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/102)).
A deployment is therefore marked healthy only once the running service reports the exact
commit that CD built.

How the three identifiers relate:

| Identifier | Where it comes from | Where it shows up |
|---|---|---|
| Git SHA (`github.sha`) | the commit CD is running for | build arg `GIT_SHA`, webhook payload `sha`, expected revision |
| Image digest (`sha256:…`) | the registry, after building that commit | `IMAGE_REF=<image>@<digest>` sent to the deploy hook; release notes |
| Running revision | `FRE_REVISION`, baked into the image as `ENV FRE_REVISION=$GIT_SHA` | `GET /ready` → `"revision"` |

The digest pins *which bytes* the host should run; the revision is what the running process
says it is. Because the revision is baked into the image, a container started from that
digest reports that commit. (Don't override `FRE_REVISION` in the host's environment: it would
make the check report whatever you set.)

`scripts/smoke_test.sh` runs [`scripts/wait_for_revision.py`](../scripts/wait_for_revision.py)
first when `FRE_SMOKE_EXPECTED_REVISION` is set (CD sets it to `github.sha`). It polls
`GET /ready` every 5 s until the answer is `200`, `status: ready` and `revision` equal to the
expected commit:

| `/ready` answer | Treated as | Effect |
|---|---|---|
| `200`, `ready`, expected revision | healthy | smoke checks continue |
| another revision (`200` or `503`) | stale: old revision still serving | keep polling |
| expected revision but `503` / not ready | starting | keep polling |
| no `revision` or `null` | older image or `FRE_REVISION` unset | keep polling |
| not JSON, or a `revision` that isn't a hex SHA | malformed (e.g. a proxy error page) | keep polling |
| connection error / timeout | unreachable | keep polling |
| still not healthy at the deadline | **deploy fails** with the last observation | red run |

The deadline is `FRE_SMOKE_REVISION_TIMEOUT_S`, set from the optional `ROLLOUT_TIMEOUT_S`
environment variable (default 300 s). Staging and production use the same step, so the
semantics are identical; publish-only runs skip it because nothing was deployed. Diagnostics
print only HTTP status, readiness and SHA-shaped revisions: never the URL, response bodies or
error text, which can name hosts. The CI Docker job runs the same check against the image it
just built, so the endpoint contract is exercised on every PR.

## One-time repository setup

1. **Default branch**: Settings → General → Default branch → `v1`.
2. **Environments**: Settings → Environments → create `staging` and `production`.
   - On `production`, add yourself under **Required reviewers**. Prod deploys then wait
     for approval.
   - To deploy, follow the checklist below for each environment.
3. **Branch protection** (Settings → Branches) for `v1`, `staging`, `prod`: require a PR
   and require the status checks `Lint & type-check` and `Tests (py3.12)`.
4. **Actions permissions**: Settings → Actions → General → Workflow permissions → enable
   *Allow GitHub Actions to create and approve pull requests* (needed by `promote.yml`).
5. **Package visibility**: after the first CD run, make the GHCR package public under
   *Packages* if you want anonymous `docker pull`.

## Deploy configuration checklist

Set these per environment (Settings → Environments → `staging` / `production`). Never paste
values into issues, PRs or workflow files; none are printed in logs.

| Name | Kind | Needed when | Value |
|---|---|---|---|
| `DEPLOY_WEBHOOK_URL` | secret | deploying | `https://` deploy hook of your host (Render, Railway, Coolify, own endpoint) |
| `APP_URL` | variable | deploying | public base URL of that environment, e.g. `https://<host>`; the smoke test calls `/health`, `/ready`, `/v1/score`, `/metrics` |
| `DEPLOY_REQUIRED` | variable | recommended once deploying | `true`: a missing webhook fails the run instead of being reported as publish-only |
| `ROLLOUT_TIMEOUT_S` | variable | optional | seconds to wait for `/ready` to report the deployed commit (default `300`); raise it for slow hosts |
| `SMOKE_API_KEY` | secret | target runs with `FRE_API_KEYS` | one of its API keys; the smoke test also checks an unauthenticated call gets `401` |

Checklist for an environment that should deploy:

1. Add `DEPLOY_WEBHOOK_URL` and `APP_URL` (and `SMOKE_API_KEY` if auth is on).
2. Set `DEPLOY_REQUIRED=true` so removing the webhook later can't silently turn deploys into
   publish-only runs.
3. `production` only: keep yourself under **Required reviewers**; the deploy job waits for
   that approval before `deploy.sh` runs, whatever the outcome.
4. Trigger CD and check the job summary says "triggered" followed by "Post-deploy smoke test
   passed … serving revision `<sha>`". A "publish only, NOT deployed" summary means no service was touched.

Workflow files and `scripts/*.sh` are linted in CI (`actionlint`, which also runs
`shellcheck` on every `run:` block, plus `shellcheck` on the scripts); run `make lint` locally.

## Pulling the image

```bash
docker pull ghcr.io/csaf111/realtime-fraud-risk-engine:staging
docker run --rm -p 8000:8000 ghcr.io/csaf111/realtime-fraud-risk-engine:staging
```
