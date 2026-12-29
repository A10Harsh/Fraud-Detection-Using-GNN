# Application gallery and walkthrough

These are **direct screenshots of the running Streamlit application**, captured on 2026-12-29 using the actual frozen **E4_Experimental_Candidate/2** model. All displayed operational records and shared attributes are invented. No historical dataset graph was imported into this demonstration.

The 48-row scenario was scored first, followed by one real UI CSV submission and its exact retry: **49 persisted transactions, 31 actual review recommendations, 83 graph nodes and 686 relationships**. Those counts describe this deliberately varied synthetic scenario, not model accuracy, fraud prevalence or financial losses.

Captures use the existing dark theme, a 1600 × 1000 CSS-pixel viewport and device scale 1.5 (2400 × 1500 PNGs). A local headless Chrome fallback was explicitly authorized after the computer-use host was unavailable. Images are unedited viewport captures: no injected content, fabricated predictions, replaced labels or synthetic UI mockups. [Capture provenance and hashes](assets/screenshots/manifest.json).

> **Known renderer limitation:** PyVis 0.3.2 discards the supplied node color when `group` is set. The current application's color legend therefore does not reliably represent types/review decisions. Use recorded `review_recommended` values, typed shapes/relationship labels and mode semantics instead. This pre-existing issue is disclosed rather than corrected in a documentation-only change. Long opaque labels can overlap; force-layout positions vary between sessions.

## Demonstration workflow

1. Open Overview and inspect the scored operational population, amounts, review counts and raw-offset trends.
2. Open Fraud Prediction → Batch CSV. Upload the [next invented transaction](assets/data/demo-next-transaction.csv), confirm complete chronological groups, then validate and score. Its actual persisted result recommends review; no threshold or flag is edited.
3. Repeat the identical submission: the stored response is reused and the transaction count stays 49.
4. Open Transactions, filter/sort records and inspect payload, model version and graph synchronization status.
5. Open its graph neighborhood. Explore shared attributes using the existing filters, navigation, pan/zoom and selected-node controls.
6. Explore the six modes below. Open Review Queue to inspect actual recommendations; it provides triage/navigation, not case disposition or confirmed-fraud adjudication.

The base [48-row scenario](assets/data/demo-transactions.csv) has 12 complete tied groups, three repeated attribute patterns and varying invented inputs. Missing/unseen values are not changed into known inference nodes. Neo4j can still display observed shared attributes from synthetic inputs; its investigation graph is separate from the model's temporal graph.

## Overview

![Live E4 overview showing 49 invented transactions, 31 review recommendations and chronological trends](assets/screenshots/overview.png)

Six metrics summarize **scored operational rows only**. Amounts use dataset units; recommendations are predictions, not confirmed fraud or prevented losses. The chart uses raw TransactionDT offsets, without an asserted calendar origin.

## Fraud Prediction

![Actual CSV validation, frozen threshold and persisted E4 result for an invented transaction](assets/screenshots/fraud-prediction.png)

The actual E4 response for invented transaction `9700000048` has calibrated probability approximately **0.9215** and `review_recommended=true` at the unchanged **0.22193047404289246** threshold. This is an illustration, not a labeled correctness assessment. The viewport is scrolled to show both the parsed input and persisted result; the experimental sidebar remains visible.

## Transactions

![Server-filtered operational transaction table with probabilities, model versions and synchronization status](assets/screenshots/transactions.png)

The table contains the 49 invented records, including both recommended and non-recommended cases. Filtering, pagination, source inspection and graph navigation use existing backend endpoints. `received_at` is the actual demo-ingestion time, distinct from the invented raw TransactionDT offsets.

## Review Queue

![Review Queue containing genuine frozen E4 recommendations on invented operational inputs](assets/screenshots/review-queue.png)

The queue contains **31 recommendations**, with the filter fixed to flagged records. It does not label them confirmed fraud or expose investigator acceptance/rejection functionality that the application does not implement.

## Global Graph

![Bounded global structural view of the synthetic demonstration graph](assets/screenshots/graph-global.png)

The captured sample contains **29 nodes and 47 edges**, rather than the complete 83-node/686-relationship persisted demo. Selected namespaces are `card1`, `device` and `p_email`; repeated invented attributes create the observed links. Shared attributes do not prove identities or fraud rings.

## Transaction Graph

![Two-hop synthetic transaction neighborhood with typed shared-attribute relationships](assets/screenshots/graph-transaction.png)

Transaction `9700000002` is the selected seed. Its bounded two-hop view has **13 nodes and 15 edges** under the three selected namespaces. This is an investigation projection, not a visualization of the discriminator's exact sampled computation graph.

## Fraud Network

![Bounded shared-attribute graph of actual E4 review recommendations in the synthetic demo](assets/screenshots/graph-fraud-network.png)

This mode selects actual recommendation records and their permitted neighbors: **25 nodes and 43 edges** in this captured view. Read recorded flags rather than the unreliable color legend. A recommendation network is not a confirmed fraud ring.

## Entity Graph

![One synthetic typed entity connected to four sampled transaction neighbors](assets/screenshots/graph-entity.png)

The selected `card1` key has persisted degree **17**, while the captured view shows **one entity and four transaction neighbors** (five nodes/four edges). The namespace filter is restricted to `card1` for legibility. Existing fit/zoom controls were used; records, relationships and styles were not edited.

## Community Graph

![Connected synthetic transaction neighborhood in Community Graph mode](assets/screenshots/graph-community.png)

The view has **13 nodes and 15 edges**. Its connected groups describe only the capped selected view; this is not full-network community detection, identity resolution or a fraud-ring finding.

## Temporal Graph

![Synthetic graph relationships filtered to a specified raw TransactionDT interval](assets/screenshots/graph-temporal.png)

The raw-offset interval **13,168,840–13,174,841** gives a bounded **26-node/42-edge** view. Offsets are not converted to dates or interpreted as verified seconds. Other graph captures use no temporal filter.

## Repeat the isolated E4 demonstration

Prerequisites: Docker/Compose, the existing locked backend/dashboard environment, prebuilt local serving images and the authorized private E4 bundle. The bundle is mounted read-only and is not distributed with this repository. This is separate from the artifact-free synthetic-rule [public quick start](../README.md).

```bash
uv run --no-sync python scripts/portfolio_demo.py start
# Streamlit: http://127.0.0.1:31851
# Follow the UI workflow above; the helper seeds the base 48-row scenario.
uv run --no-sync python scripts/portfolio_demo.py stop
```

The helper accepts only a marked `fraud-portfolio-*` project, uses separate file secrets and project-scoped database volumes, never attaches the original application databases, and runs no historical importer. It uses ports 31800/31851; occupied ports fail rather than killing their owner. Stop retains named volumes. Repeated start reuses the original scoring response; model replay verifies existing records. Private state/logs live under ignored `artifacts/portfolio/private/`.

Published CSVs use LF for Git whitespace consistency; screenshots used equivalent CRLF inputs. Parsed field values are identical, and both byte-hash forms are recorded in the capture manifest. A repeated capture can differ in ingestion time, graph positions and browser rendering; screenshots are not claimed to be pixel-deterministic.

## Verification and boundaries

All five pages and six graph modes were exercised in a real browser. Every persisted payload and every graph node/association was checked against the 49 published invented inputs. No training/imported graph nodes were present. Source hashes of 19 backend and 10 dashboard modules matched the checkout. All 49 rows survived full stack recreation with exact retry and no duplicates. Demo containers were stopped and volumes retained.

The original application PostgreSQL remained at two rows/two predictions and migration `0015_backend`; original containers were not started/stopped. No checkpoint, calibration, threshold, application code, dependency or DVC lock changed. The screenshots demonstrate functionality, not production approval or external validation. E4 held-out operating failures, model risks and image vulnerabilities remain open.
