# memo 运维排障手册

这份文档只记录真实存在的本地 CLI 入口，避免排障时照着不存在的命令跑。

## 基础检查

```bash
python -m app.ops.cli check
python -m app.ops.cli config
python -m app.ops.cli migrations
python -m app.ops.cli retrieval-status
python -m app.ops.cli host-contract
```

## Worker 与流水线

```bash
python -m app.ops.cli worker
python -m app.ops.cli pipeline-status --user-id demo-user --session-id demo-session
python -m app.ops.cli pipeline-retry --user-id demo-user --session-id demo-session --stage l1
python -m app.ops.cli pipeline-retry --user-id demo-user --session-id demo-session --stage l1 --execute
python -m app.ops.cli recover --user-id demo-user --session-id demo-session
```

## Persona / Scenario

```bash
python -m app.ops.cli persona-status --user-id demo-user
python -m app.ops.cli persona-review-list --user-id demo-user
python -m app.ops.cli scenario-rollback --user-id demo-user --session-id demo-session --snapshot-path /tmp/memo/snapshots/scenarios/demo-user/xxx.json
python -m app.ops.cli persona-rollback --user-id demo-user --session-id demo-session --snapshot-path /tmp/memo/snapshots/personas/demo-user/xxx.json
```

## 诊断与回放

```bash
python -m app.ops.cli runbook
python -m app.ops.cli preflight --action reindex --user-id demo-user
python -m app.ops.cli export-diagnostic --user-id demo-user --session-id demo-session --output /tmp/memo-diagnostic
python -m app.ops.cli playback --user-id playback-user --session-id playback-session
python -m app.ops.cli playback-history --user-id playback-user --session-id playback-session
```
