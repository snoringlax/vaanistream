# Contributing to VaaniStream

Thank you for helping improve VaaniStream.

The free core is licensed under the Apache License 2.0. The owner also sells commercial licenses for paid modules. A contribution has to leave the owner free to license the combined work that way.

## Developer Certificate of Origin

By contributing, you certify the Developer Certificate of Origin 1.1:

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

## Relicensing grant

Apache 2.0 already lets the owner use contributions in the free core. Commercial licensing of paid modules needs a further grant, because a contributor might otherwise keep a separate claim on the contribution.

By submitting a contribution, you grant the copyright owner, GitHub user `snoringlax`, a perpetual, worldwide, irrevocable, royalty-free license to use, reproduce, modify, distribute, sublicense, and relicense your contribution, including under the Apache License 2.0 and under commercial license terms chosen by the owner. This grant includes the right to offer the contribution as part of a paid VaaniStream module.

You keep the copyright in your contribution. You confirm that you have the right to give this grant.

If you cannot give this grant, do not submit the contribution. Open an issue first.

## What not to contribute

- Paid-language turn-detector rules, weights, or data tables. Those belong in the private commercial module, not in this public repository.
- LiveKit model files.
- Dataset audio whose license does not allow the use you intend.
- Secrets, API keys, or personal call recordings.

## Tests

Run the tests without `SARVAM_API_KEY`:

```bash
pytest
python3 benchmark_compare.py --mock
```
