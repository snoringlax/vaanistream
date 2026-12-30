# Contributing to VaaniStream

Thank you for helping improve VaaniStream.

The project is currently licensed under the PolyForm Noncommercial License 1.0.0. The owner may later relicense the work, including under commercial terms. A contribution has to leave the owner free to do that.

## Contributor license agreement

By submitting a contribution, you agree to this contributor license agreement.

You grant the copyright owner, GitHub user `snoringlax`, a perpetual, worldwide, irrevocable, royalty-free license to use, reproduce, modify, distribute, sublicense, and relicense your contribution. This grant includes the right to relicense the contribution under the current project license, under a more permissive license, and under commercial license terms chosen by the owner.

You keep the copyright in your contribution. You confirm that you have the right to give this grant.

If you cannot give this grant, do not submit the contribution. Open an issue first.

## Developer Certificate of Origin

By contributing, you also certify the Developer Certificate of Origin 1.1:

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

Sign each commit with:

```
Signed-off-by: Your Name <your.email@example.com>
```

Use `git commit -s`.

## What not to contribute

- LiveKit model files.
- Dataset audio whose license does not allow the use you intend.
- Secrets, API keys, or personal call recordings.

## Tests

Run the tests without `SARVAM_API_KEY`:

```bash
pytest
python3 benchmark_compare.py --mock
```
