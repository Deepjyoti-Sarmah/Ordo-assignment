# Ordo spatial mapping take-home

This project will turn two worn-camera walks into a metric 3D map, an object inventory linked to source frames, and a documented change between visits. The current pipeline reconstructs one legacy development capture locally; it does not yet validate the final phone footage.

## Reconstruct the development sample

See [sample setup, reproduction, and report interpretation](docs/first-reconstruction.md). The geometry milestone requires both gates to pass; producing the artifacts alone is not a pass.

## Start an agent session

Requirements: Git, Python 3.10+, Pi 1.9.1+ with an authenticated `openai-codex` provider, and an authenticated `gh` CLI for tracker operations.

```bash
python3 scripts/agents.py orchestrate
```

Start with `/skill:to-spec` or an existing approved spec. Use `/to-ticket` to draft its GitHub issue graph and `/implement-spec <spec-ref>` to run it. See [the agent workflow](docs/agents/workflow.md) for ticket manifests, parallel dispatch, independent review, and retry policy.

```bash
python3 -m unittest discover -s tests -p test_agents.py -v
```

The public repository must not contain raw capture media, agent transcripts, or credentials. Publish only redacted outputs and share any original recordings through an authorised channel.
