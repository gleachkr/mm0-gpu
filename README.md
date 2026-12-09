# mm0-gpu

An experimental highly parallel [Metamath Zero](https://github.com/digama0/mm0) 
verifier.

```
mm0-gpu [--hybrid | --gpu] FILE.mmb < FILE.mm0
```

| Wall time, proofs + specification | [Lean0](https://github.com/gleachkr/Lean0) certificate (6.8 GB, 2.9M statements) | set.mm translation (43 MB, 52K statements) |
|---|---|---|
| mm0-c | 32 s | 0.34 s |
| mm0-gpu, 1 CPU thread | 28 s | 0.22 s |
| mm0-gpu, 8 CPU threads | 4.3 s | 0.07 s |
| mm0-gpu `--gpu` | 6.0 s | 0.2 s |
| mm0-gpu `--hybrid` (CPU + GPU) | 3.1 s | 0.12 s |

Build with `cargo build --release` or `nix build`; `tools/build-pgo.sh TRAIN.mmb [TRAIN.mm0]` builds with profile-guided optimisation (about 5% faster on the CPU). A Nix-built binary outside NixOS needs [nixGL](https://github.com/nix-community/nixGL) for the GPU modes: `nix run github:nix-community/nixGL#nixVulkanIntel -- mm0-gpu --hybrid ...`.

Measured on an i7-9700K (8 cores) with a Radeon RX 5700, file in the page 
cache; both verifiers are built with profile-guided optimisation, trained on 
the set.mm translation, and mm0-c with raised capacity limits. If the file is 
not cached, then verification is bottlenecked by disk IO (13.5 s for the 
certificate on a SATA SSD).
