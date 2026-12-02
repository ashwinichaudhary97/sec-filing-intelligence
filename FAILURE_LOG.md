# Project Failure Log

## Purpose

Document meaningful implementation failures, unsuccessful
experiments, dependency issues and deployment problems.

## Logging Rules

- Assign each failure a unique identifier.
- Record observed behavior rather than assumptions.
- Mark unknown root causes explicitly.
- Record attempted fixes and their outcomes.
- Mark failures resolved only after verification.
- Preserve unsuccessful experiment results.
- Never include credentials or sensitive information.

## Summary

- Total recorded failures: 0
- Resolved failures: 0
- Open failures: 0
- Total recorded warnings: 1
- Resolved warnings: 1
- Open warnings: 0

## Failure Entries

No failures recorded yet.

## Entry Template

- Failure ID:
- Title:
- Date:
- Phase and step:
- Expected behavior:
- Actual behavior:
- Root cause:
- Attempted fixes:
- Resolution:
- Verification:
- Status:
- Lesson learned:

## Warnings

### W001 - uv hardlink fallback

- Date: 2026-12-02
- Phase and step: 0.3.7
- Expected behavior: Install the project package.
- Actual behavior: Installation succeeded with a hardlink fallback warning.
- Cause: The uv cache is on C: and the project is on D:.
- Resolution: Configure project-specific copy mode.
- Verification: Reinstallation, lockfile validation and package import succeeded with exit code 0. No hardlink warning appeared.
- Status: Resolved.
- Lesson learned: Hardlinks cannot span separate filesystem volumes.
