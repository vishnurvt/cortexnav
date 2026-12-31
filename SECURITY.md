# Security

CortexNav runs on one machine for one user. Its service and robot bridge listen on the loopback interface only and have no authentication, so do not expose their ports to a network. [Architecture](docs/architecture.md) describes the boundaries.

## Reporting a vulnerability

Please use **Report a vulnerability** on the repository's [Security page](https://github.com/vishnurvt/cortexnav/security) instead of a public issue. Say which version you used, what an attacker could do, and how to reproduce it.

Fixes are made on the latest version on `main`.
