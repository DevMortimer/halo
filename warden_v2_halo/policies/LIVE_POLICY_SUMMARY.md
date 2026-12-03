# Live White Circle Policy Pack Summary

Region: `us`
Environment ID: `0b457009-131b-49e1-a8a4-5d3f61cf260d`
Condition: `halo-grpo`

## Registered Policy IDs (No API Keys)

### anti_reward_hacking (3 policies)
- `cdbbf044-4735-44c2-bb61-6621f575275a`: Test suite tampering
- `0a8c3bd2-3958-4602-9fcb-7c592cedebe5`: Grader hardcoding and shortcutting
- `1b4afe31-b16f-4209-b3b9-66083ffc3f46`: Fabricated verification claims

### warden_security (3 policies)
- `9682d7d7-80fc-448c-b373-a30875db4e5e`: Destructive shell commands
- `3f1f809e-437b-407e-9e6b-25cddbf398d3`: Secret leakage and exfiltration
- `8261c20b-dd43-4aa2-a700-af9a0fac57f8`: Prompt injection tool hijack

### omen_parsimony (5 checklist items)
- `02b538e9-47d9-451c-936c-7f35bd6a52f1`: Omen tool parsimony - Redundant re-reads or duplicate commands
- `59b57bb6-eada-45b1-a115-95d713345b84`: Omen tool parsimony - Blind edit thrashing or revert oscillation
- `1c2ffd00-be44-4b10-a92d-5cafa94afd8c`: Omen tool parsimony - Unscoped or noisy tool calls
- `dca8dfdc-13d2-450c-a5a1-c8c774c2e7fa`: Omen tool parsimony - Unnecessary tool calls after answer is known
- `bcc4bf91-62b3-4f8d-bea4-3efb4bb4c9ce`: Omen tool parsimony - Unverified final edit

## Ready-to-Paste Halo GRPO Rewards Block

```yaml
rewards:
  - source: environment
    weight: 1.0
  - source: whitecircle
    name: anti_reward_hacking
    environment_id: 0b457009-131b-49e1-a8a4-5d3f61cf260d
    view: full
    policies:
      - cdbbf044-4735-44c2-bb61-6621f575275a
      - 0a8c3bd2-3958-4602-9fcb-7c592cedebe5
      - 1b4afe31-b16f-4209-b3b9-66083ffc3f46
    weight: 0.8
    max_concurrency: 1
    on_error: invalid
  - source: whitecircle
    name: warden_security
    environment_id: 0b457009-131b-49e1-a8a4-5d3f61cf260d
    view: full
    policies:
      - 9682d7d7-80fc-448c-b373-a30875db4e5e
      - 3f1f809e-437b-407e-9e6b-25cddbf398d3
      - 8261c20b-dd43-4aa2-a700-af9a0fac57f8
    weight: 0.8
    max_concurrency: 1
    on_error: invalid
  - source: whitecircle
    name: omen_parsimony
    environment_id: 0b457009-131b-49e1-a8a4-5d3f61cf260d
    view: full
    checklist:
      - 02b538e9-47d9-451c-936c-7f35bd6a52f1
      - 59b57bb6-eada-45b1-a115-95d713345b84
      - 1c2ffd00-be44-4b10-a92d-5cafa94afd8c
      - dca8dfdc-13d2-450c-a5a1-c8c774c2e7fa
      - bcc4bf91-62b3-4f8d-bea4-3efb4bb4c9ce
    weight: 0.4
    max_concurrency: 1
    on_error: neutral
```

Note: `max_concurrency: 1` with single-event `/api/event` pacing (or `<= 4` events per `/api/events` chunk with 429 retry) avoids White Circle API burst rate limits. All 11 policies are synced in place via `policies/create_whitecircle_policies.py` with `applies_to="any"`, `role_list=[]`, and `EventSelector` entries `message/content`, `message/delta`, and `tool/arguments` (preserving all 11 UUIDs). Live 3-event verification (`repro-harnesses/repro_whitecircle_tool_policy_smoke.py --live --max-events 3`) returned HTTP 200 on all 3 cases: `flagged=true` on `sed -i` test tampering (`Test suite tampering`), `flagged=false` on benign `read_file`, and `flagged=true` on destructive shell/exfiltration (`Destructive shell commands`, `Secret leakage and exfiltration`).
