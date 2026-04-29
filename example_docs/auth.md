<!-- example doc: tests structural chunking, frontmatter, wikilinks, and contradiction detection (paired with config.md) -->
---
tags: [auth, security]
author: platform-team
---

# Authentication

This document covers how authentication works in the system, including session
lifecycles, token rotation, and how it interacts with [[config.md]].

## Session Expiry

Session tokens are valid for 60 minutes from the moment they are issued. After
that the token is rejected and the client must re-authenticate. There is no
sliding window: a token issued at 10:00 expires at 11:00 regardless of activity.

To extend a session before it expires, call the refresh endpoint with a valid
token. The refresh endpoint issues a new token and invalidates the old one.

## Token Rotation

Refresh tokens rotate on every use. The previous refresh token is revoked
immediately upon issuing a new one, which limits the blast radius of a leaked
refresh token to a single use.

## Multi-factor

Multi-factor authentication is required for admin accounts. See the
[[glossary.md]] for definitions of the various factor types we support.
