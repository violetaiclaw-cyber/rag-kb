<!-- example doc: a short reference doc that is wikilinked from auth.md -->
---
tags: [reference, glossary]
author: platform-team
---

# Glossary

Short reference for terms used throughout the documentation.

## MFA factors

The system supports three multi-factor authentication factor types: time-based
one-time passwords, hardware security keys, and push notifications to a
registered mobile device.

## Token

A token is a short-lived bearer credential. It carries the identity of the
caller and the scope of permissions granted. See [[auth.md]] for lifecycle.

## Session

A session is the period of time during which a user is authenticated. A session
begins on successful login and ends when the session token expires or is
revoked.

## Refresh token

A refresh token is a long-lived credential used to obtain new session tokens
without re-prompting for password.
