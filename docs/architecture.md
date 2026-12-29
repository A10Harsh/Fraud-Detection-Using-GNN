# Architecture

These diagrams describe the implemented experimental system. Solid paths are implemented; the deployment diagram marks prepared, unexecuted remote delivery separately. E4 has no production approval. See the [evidence inventory](portfolio_evidence.md) for source contracts and limitations.

## End-to-end system

![Offline model development, ordered E4 serving and asynchronous investigation projection](assets/diagrams/system-architecture.svg)

The private frozen bundle supplies weights, preprocessing, calibration and unlabeled history. Streamlit uses authenticated FastAPI endpoints only. PostgreSQL is authoritative; Neo4j receives a recoverable investigation projection. Model graph extraction uses indexed in-memory temporal history, not a Neo4j query. [Editable source](assets/diagrams/system-architecture.mmd) · [backend contracts](phase_15_backend.md).

## Data science and ML pipeline

![Chronological preparation, four-model comparison and frozen held-out evaluation](assets/diagrams/ml-pipeline.svg)

Training fits and vocabularies are isolated from later observations. Complete tied offsets remain together; historical features and sampled graph context precede each prediction strictly. The middle validation subset selects calibration/thresholds; the final subset evaluates those frozen choices without feedback. Only E4 received the later held-out evaluation reported here. DVC and MLflow record lineage and experiments, but private source artifacts and stale DVC fingerprints limit fresh-checkout reproduction. [Editable source](assets/diagrams/ml-pipeline.mmd) · [comparison](phase_9bc_comparative_evaluation.md) · [held-out report](phase_9d_heldout_evaluation.md).

## Actual standalone E4 AGAEP-HGNN

![Standalone focal-trained E4 with a training-only Generator and clean inference discriminator](assets/diagrams/e4-agaep-hgnn.svg)

This is the **standalone E4 checkpoint**, not the separate PyG `HeteroConv`/`SAGEConv` implementation. The source is the archived executed Kaggle notebook, reconciled checkpoint signature, bundle `model_config.json` and tracked [clean discriminator](../src/fraud_detection/models/phase9a_standalone.py). Original source-training Git/MLflow identifiers were unavailable and have not been invented.

| Contract | Verified value |
| --- | --- |
| Transaction features | Ten frozen features; Linear 10 → 64 |
| Entity namespaces | Fourteen typed embedding tables, width 64 |
| Discriminator | Two explicit heterogeneous layers; seed head Linear 64 → 1 |
| Layer update | Per-relation means/transforms; presence-normalized averaging; residual, LayerNorm, ELU; dropout 0.2 during training |
| Generator | Seed relation-attention linear head; endpoint-pair MLP; historical-edge gates shared across message directions |
| Recorded E4 training | Focal alpha 0.75/gamma 2, adversarial weight 1, removal budget 0.2, seed 42 |
| Sampling | Separate strict-prior seed views; recorded fanout 5 |
| Clean serving | No Generator/perturbation; frozen Platt transform and threshold 0.22193047404289246 |

Missing and unseen associations do not create shared inference nodes. The diagram's 14 namespaces imply 28 message directions; Neo4j stores 14 logical transaction→attribute relation kinds without duplicating reverse edges. Neither shared attributes nor adversarial training establishes verified identities, fraud rings or demonstrated robustness to every attack. [Editable source](assets/diagrams/e4-agaep-hgnn.mmd) · [compatibility boundary](phase_9a_local_inference.md) · [separate PyG architecture](phase_7b_hgnn_architecture.md).

## Real-time inference sequence

![Idempotent ordered scoring, atomic PostgreSQL commit and replayable Neo4j delivery](assets/diagrams/inference-sequence.svg)

The writer lease and process lock cover mutable inference. Idempotency lookup precedes chronology rejection so an exact committed retry can return its original response. All tied rows score before history updates. A state journal protects history/RNG; an ambiguous commit error blocks serving until restart/replay. Predictions and the outbox commit in one SQL transaction. Neo4j commit precedes outbox acknowledgement, so acknowledgement loss replays idempotent MERGE writes. Graph visibility is eventual and excluded from HTTP scoring latency. [Editable source](assets/diagrams/inference-sequence.mmd) · [recovery and failure tests](phase_18_closure.md).

## Docker and CI/CD

![Isolated local Compose services and separately authorized publishing and deployment gates](assets/diagrams/docker-cicd.svg)

Separate CPU-only API/dashboard images run non-root with health checks and resource limits. PostgreSQL/Neo4j have project-scoped persistent volumes and no published database ports. Local file secrets and the private E4 bundle stay outside images. Optional MLflow is internal-only and is not queried during each score.

CI configuration includes Ruff/Pytest, isolated database integration, migrations, ARM64/AMD64 builds, scans and synthetic E2E. Protected opt-in publishing scans exact image candidates before pushing immutable references; only that job grants `packages: write`. Deployment is a separate manual, protected, digest-based workflow requiring reviewed backups. Remote execution, server-side environment protections, HTTPS and signed provenance are not claimed as verified. Unfixed HIGH vulnerabilities remain open. [Editable source](assets/diagrams/docker-cicd.mmd) · [operations](phase_18_containers.md) · [security and closure](phase_18_closure.md).

## Edit and regenerate

Sources and [shared renderer configuration](assets/diagrams/mermaid-config.json) are tracked next to SVGs. The [render manifest](assets/diagrams/manifest.json) records renderer versions and source/output hashes. White backgrounds, navy text and teal/indigo/amber accents keep labels readable on both GitHub themes. Diagram descriptions are embedded for accessibility. No remote renderer receives private data.

Install Mermaid CLI **11.12.0** in an external temporary tools directory with browser-download scripts disabled; use an existing Chromium executable. This is documentation tooling, not a project/runtime dependency. Then run:

```bash
python3 scripts/render_portfolio_diagrams.py \
  --renderer /path/to/tools/node_modules/.bin/mmdc \
  --browser /path/to/chromium
```

Review every SVG at README width after edits. Do not replace actual architecture with a generic GNN diagram or move training-only perturbation into the serving path.
