# Security notes

## The page ships an Upstash write token, on purpose

`docs/index.html` (and `examples/dino/viewer/index.html`) contains:

```js
window.__DINO_SHARE={url:"https://fluent-foxhound-289270.upstash.io",token:"..."};
```

This repository is **public**, so that token is public. It is a deliberate,
bounded trade, not an accident — but anyone forking or auditing this project
should understand exactly what it does and does not grant.

### Why a write-capable token has to ship

The page's whole cooperative feature is that a visitor who evolves a better
agent can publish it for everyone else. Publishing is a Redis `SET`/`EVAL`,
so the browser needs write access.

Measured, not assumed:

- Upstash has **no per-key scoped tokens** — `GET /v2/redis/acl` and
  `/v2/redis/tokens` both return 404.
- The read-only token **cannot** run `SET` or `EVAL` — 403 `NOPERM`.

So the only options were "no cooperative publishing" or "ship a write token
for one dedicated database". The second was chosen.

### Measured blast radius

Verified against the live endpoint:

| Probe | Result |
|---|---|
| `DBSIZE` / `KEYS *` on the dino database | 200 — **1 key**, `dino:best:v1` |
| Upstash **control plane** (`api.upstash.com/v2/redis/databases`) | **401 — blocked** |
| Any other Upstash database endpoint | **not reachable** |
| `UPSTASH_API_KEY` / `UPSTASH_EMAIL` anywhere in the repo | **absent** |
| Those account secrets anywhere in **git history** (`git log -S`) | **absent** (scan proven by a positive control that *does* find `__DINO_SHARE`) |

The database is single-purpose and holds exactly one key: the shared training
blob. The account API key — which could create or delete databases — is never
read by the build and never reaches the page.

### Worst case

An attacker can read, overwrite or delete `dino:best:v1`. That is the shared
training blob. The consequences are bounded by design:

- Any client with a better model republishes it immediately.
- The compare-and-promote script self-heals when it finds a corrupt value.
- Incoming payloads are **untrusted on both directions** — `validate()` in
  `share.js` rejects a wrong schema, a score that disagrees with the champion
  it describes, or a genome missing the fields the policy reads.
- An imported champion must **re-earn its bar locally** before it can block
  anything, so a vandalised or lucky entry cannot freeze other users' search.

No user data, credentials or personal information is stored in that database.
Contributor attribution is an opt-in nickname and a locally generated random
UID — there is no account, no password and no authentication to compromise.

### What is actively prevented

`scripts/check-leaks.py` runs before every publish and **fails the build** if
the page contains the Upstash account API key, the account email, the dino
read-only token, or any other long secret from the shared environment file.

It ends with a **positive control**: a planted sentinel must be detected, or
the check fails itself. A silently broken scanner is indistinguishable from a
clean page, so "no leaks found" is only trusted when the scanner has just
proved it can find one.

### If the token must be rotated

1. Rotate it in the Upstash console (or recreate the `dino` database).
2. Put the new credentials in the gitignored file named by
   `DINO_REDIS_CONFIG` (default `/var/minis/workspace/dino-redis.json`).
3. `npm run share:inject && npm run build:pages && npm run check:leaks`
4. Commit and push.

Rotating does **not** require rewriting git history: the old token only ever
reached one throwaway database, and revoking it is sufficient.
