<!-- example doc: H1/H2/H3 hierarchy used to verify structural chunking produces clean splits -->
---
tags: [architecture, reference]
author: platform-team
---

# System architecture

This document gives a top-down overview of the system. It links into [[auth.md]],
[[config.md]], and [[deploy.md]] where each subsystem is detailed.

## Services

The system is composed of three services that communicate over an internal
service mesh.

### API gateway

The API gateway terminates TLS, applies rate limiting, and forwards requests to
backend services. It is the only service exposed externally.

### Worker pool

Workers consume jobs from a queue. They scale horizontally based on queue depth.
Each worker is stateless.

### Storage

The storage tier is a sharded relational database with read replicas. All
writes go to the primary; reads can be served by any replica.

## Data flow

A request enters the API gateway, is forwarded to the appropriate service,
which may enqueue a background job for the worker pool. Results are written
back to storage.

### Synchronous path

The synchronous path covers requests that complete inside the gateway timeout
of 30 seconds. Most user-facing reads use this path.

### Asynchronous path

Long-running work is handed off to the worker pool. The client polls a job-status
endpoint until the work completes.

## Observability

All services emit structured logs and metrics. Traces are sampled at 5% by
default and at 100% for requests that fail.
