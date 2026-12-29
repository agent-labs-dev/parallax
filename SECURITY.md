# Security policy

## Reporting a vulnerability

Please do **not** open a public issue. Report it privately through GitHub's
private vulnerability reporting ("Report a vulnerability" under the
repository's Security tab) at
[the private reporting form](https://github.com/agent-labs-dev/parallax/security/advisories/new). Reports become private GitHub security
advisories: they are visible only to maintainers and the reporter until a fix
is published.

We aim to acknowledge reports within 5 working days and will agree a disclosure
timeline with you. By default we:

- confirm and reproduce the report privately;
- ship a fix and a public advisory in the same release;
- credit you in the advisory unless you ask not to be;
- withhold details until the fix is out.

Please include a short description, the affected version, a minimal
reproduction or evidence, and any proposed mitigation. Do not include secrets
or customer data.

## Scope

Parallax runs third-party agent harnesses against a mock world, so the security
boundary matters. In scope:

- escape from a harness's container, or network access from one that is given none;
- reaching another trial's world, or trusted verify output, from inside a harness;
- a harness under test influencing its own grade other than through world state,
  workspace or answers (grader tampering);
- leaking the run's API keys to a harness, a log or an error;
- secrets or private data in the published tree, wheel or images.

A harness installed as a package runs in the same process as Parallax and is trusted. Only what it runs in a container
is confined.

## Supported versions

Only the latest release receives fixes. There is no backport line.
