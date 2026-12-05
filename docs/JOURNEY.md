# Journey

Short, because this one mostly worked.

1. **Bring-up (2026-12-04).** The robbert229 fork of MiaAI-Lab's TensorFold recipe: `./start.sh`
   builds the image, downloads the checkpoint and loads ~41 GiB of weights. The
   defaults (262K window, 5 streams, fp8 KV, vision, MTP drafts) were kept for every test.
2. **Ladder, NIAH.** Same test shapes as the other playbooks in this series. 5/5 needles at every
   depth to 244,788 tokens; ~4k tok/s prefill; ~80 tok/s single stream, 184 aggregate at 5.
3. **Past the recipe's cap.** `start.sh` refuses `CONTEXT > 262144`. The model config declares
   1,048,576 positions and the engine is built with that geometry, so we ran `start.sh`'s own docker
   command with `--context 1048576 --parallel 1` (now `scripts/serve-1m.sh`). The 1M needle passed
   cold (545 s) and cached (0.8 s). The default lane was restored afterwards.
4. **SWE-bench Pro on ARM (2026-12-05), abandoned.** The x86 scoring box was off, so the 40-instance
   run went onto the Spark with QEMU user-mode emulation. First attempt: every instance
   `LimitsExceeded` with an empty patch, because the sweap images' `ENTRYPOINT /bin/bash` turns the
   keep-alive `sleep 2h` into exit 126; fixed with `--entrypoint ""`. Second attempt produced real
   patches, but grading showed QEMU 8.2.2 segfaults on Node 22 worker threads (`QEMU internal
   SIGSEGV`), so JS test suites never run, for the grader or for the agent. Both runs were discarded;
   SWE-bench Pro will be done on x86 like the companion repos.
