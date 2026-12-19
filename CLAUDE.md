# flash-attention-fp16

The patches, build script and records of a FlashAttention 2.8.3 wheel for sm_120 cards with fp16
accumulation. The repo holds no FlashAttention source: `build.sh` downloads the 2.8.3 sdist and
applies the patches it lists from `patches/`, in that order.

## Where things are

| what | where |
|---|---|
| What the wheel does, its error and speed tables, the switches | `README.md` |
| The patches and their order, the Windows build, a development tree for a new patch | `docs/build.md` |
| What each change measured on its own, and what was tried and left out | `docs/notes.md`, `patches/dropped/` |
| The shapes and value ranges the error figures hold for | `docs/limits.md` |
| One record per change | `reports/` |
| A check of an unpacked wheel on an sm_120 card | `smoke.py` |
| Error against fp32 over length, temperature, V scale and a dO outlier | `grid.py` |

On the author's box the development trees, the bench and ncu scripts and the attention captures
live outside this repo, in a private checkout: `finished/fa2_sm120/fa2_dev.md` there (private) says
where each is and how a build is measured.

## Working here

- A new patch is the diff of a development tree whose first commit is the shipped patches
  (`docs/build.md`, Working on a patch). A patch that ships gets its line in `build.sh`, its row in
  the table of `docs/build.md` and its name in that file's patch loop, all in the same order.
- A build is CPU only. Each `cicc` takes about 5 GB, so `MAX_JOBS` stays at 6 on a 64 GB box; a
  change to a kernel header rebuilds every translation unit.
- A new path goes behind an environment variable read on each call, as one more traits
  instantiation, so the shipped path and the new one run in one process on one build.
- A kernel's time is read with the arms alternated in one process, at one token count that is a
  multiple of 64 and one that is not (`reports/dotile.md`).
- A report keeps what was measured and what is concluded from it in separate sections (Facts,
  Interpretation), as the files in `reports/` do.
- A release changes `LOCAL_VERSION`'s default in `build.sh` and the tag in `README.md`'s Install.
