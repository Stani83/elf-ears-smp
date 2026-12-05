# ElfEarsSMP (SKSE plugin)

SKSE plugin for the Skyrim SE/AE mod "Elf Ears SMP": rotates the ear hinge bones (`EESMP Ear R0/L0`, renamed by FSMP
with an auto prefix) so that the FSMP ear physics can twitch the ears. Papyrus API: script `EESMP_Native`
(`Twitch`, `TwitchEx`, `StopTwitch`, `SetEarPose`, `GetHingeCount`, `GetVersion`).

Build: `python tools/fetch_dependencies.py`, `cmake -S . -B build -A x64`, `cmake --build build --config Release`.
Timing: SKSE task every ~15 ms from a worker thread (Actor::Update is not called for SexLab scene actors).
GitHub Actions builds on push to `main` and publishes the DLL/PDB to the `dist` branch.

Dependency setup follows Wingflight 0.4.5 (GPL-3.0-or-later). License: GPL-3.0-or-later.
