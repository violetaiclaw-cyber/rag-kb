<!-- example doc: tests standard markdown links to architecture.md and wikilinks to auth.md, plus structural chunking -->
---
tags: [deploy, infrastructure]
author: ops
---

# Deployment

The deployment pipeline is described here. See also the [architecture](architecture.md)
overview for a higher-level view, and [[auth.md]] for details on how session
tokens behave through deploy windows.

## Stages

There are three stages in the deploy pipeline: build, test, and rollout. The
build stage produces a container image. The test stage runs unit and integration
tests against that image. The rollout stage promotes the image to production.

## Rollout strategy

Rollouts are blue-green by default. The new version receives 10% of traffic for
ten minutes, then 50% for thirty minutes, then 100%. If error rates exceed 2%
at any stage, the rollout halts and traffic returns to the previous version.

## Rollback

Rollbacks are automatic on error rate threshold breaches. They can also be
triggered manually with the `kb rollback` command in the deploy CLI.
