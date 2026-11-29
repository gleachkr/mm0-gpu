# mm0-gpu

An experimental highly parallel [Metamath Zero](https://github.com/digama0/mm0) 
verifier.

```
mm0-gpu [--hybrid | --gpu] FILE.mmb < FILE.mm0
```

| Wall time, proofs + specification | [Lean0](https://github.com/gleachkr/Lean0) certificate (6.8 GB, 2.9M statements) | set.mm translation (43 MB, 52K statements) |
|---|---|---|
| mm0-c | 31 s | 0.32 s |
| mm0-gpu, 8 CPU threads | 6.4 s | 0.07 s |
| mm0-gpu `--gpu` | 6.0 s | 0.2 s |
| mm0-gpu `--hybrid` (CPU + GPU) | 3.8 s | 0.14 s |

Build with `cargo build --release` or `nix build`. A Nix-built binary outside NixOS needs [nixGL](https://github.com/nix-community/nixGL) for the GPU modes: `nix run github:nix-community/nixGL#nixVulkanIntel -- mm0-gpu --hybrid ...`.

Measured on an i7-9700K (8 cores) with a Radeon RX 5700, file in the page 
cache; mm0-c is built with raised capacity limits and profile-guided 
optimisation. If the file is not cached, then verification is bottlenecked by 
disk IO (13.5 s for the certificate on a SATA SSD).
