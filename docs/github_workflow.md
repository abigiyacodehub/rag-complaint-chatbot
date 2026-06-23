# Git and GitHub Workflow

This repository uses conventional commits and task-oriented branches.

## Branches

- `main`: submission-ready code.
- `task-3-task-4-rag-ui-refinement`: refinement branch used for the final rubric pass.

Recommended branch naming for future work:

- `task-1-eda-preprocessing`
- `task-2-embedding-indexing`
- `task-3-rag-evaluation`
- `task-4-chat-interface`

## Pull Requests

The expected workflow is:

1. Create a task branch from `main`.
2. Commit with a conventional message such as `feat: add rag generator`.
3. Push the task branch.
4. Open a GitHub Pull Request into `main`.
5. Merge only after tests pass.

The local environment does not include the GitHub CLI, so PR creation must be completed in the GitHub web interface when needed.

## CI/CD

GitHub Actions is configured at `.github/workflows/unittests.yml` and runs the unit test suite on pushes and pull requests.
