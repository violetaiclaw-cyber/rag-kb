<!-- example doc: contains the intentional contradiction with auth.md (different session expiry duration) -->
---
tags: [config, infrastructure]
author: platform-team
---

# Configuration reference

This document describes runtime configuration values, including the session
timeout setting that overrides the default behaviour described in
[[auth.md#session-expiry]].

## Session timeout

Session tokens last 90 minutes. The runtime config flag `session.timeout_minutes`
controls this and defaults to 90. Operators can lower this for environments
that handle sensitive workloads.

## Cache settings

The config-cache TTL is 5 minutes. Reads always hit the cache first. Writes
invalidate the cache for the affected key.

## Feature flags

Feature flags are loaded once at process start. They do not auto-refresh.
Restart the process to pick up flag changes.
