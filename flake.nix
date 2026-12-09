{
  description = "mm0-gpu: a parallel CPU/GPU verifier for Metamath Zero proof files";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # mm0-c, the reference verifier the fuzzers compare against
    mm0.url = "github:gleachkr/mm0";
  };

  outputs = { self, nixpkgs, mm0 }:
    let
      # The GPU path is Vulkan compute and the file reader uses Linux calls.
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system} system);

      mm0-gpu = pkgs: pkgs.rustPlatform.buildRustPackage {
        pname = "mm0-gpu";
        version = "0.1.0";
        src = pkgs.lib.fileset.toSource {
          root = ./.;
          fileset = pkgs.lib.fileset.unions [ ./Cargo.toml ./Cargo.lock ./src ];
        };
        cargoLock.lockFile = ./Cargo.lock;
        cargoBuildFlags = [ "--bin" "mm0-gpu" ];
        # the test suite is the fuzzers, which need mm0-c and test files
        doCheck = false;
        # The Vulkan loader is opened at run time, and only by --gpu and
        # --hybrid. On NixOS it finds the GPU driver through
        # hardware.graphics. On other distributions a Nix binary cannot load
        # the host's driver, so run the GPU modes through nixGL:
        #   nix run github:nix-community/nixGL#nixVulkanIntel -- mm0-gpu --hybrid ...
        # (that wrapper is Mesa, so it covers AMD and Intel; NVIDIA needs
        # nixGL's nixVulkanNvidia and --impure).
        postFixup = ''
          patchelf --add-rpath ${pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ]} $out/bin/mm0-gpu
        '';
        meta.mainProgram = "mm0-gpu";
      };

      # mm0-c has fixed capacities that large certificates overflow (name
      # tries, expression store, input buffer, unify stack). Capacity only:
      # every access is bounds-checked. Past 2 GB of static arrays the medium
      # code model is needed to link. tools/build-mm0c.sh does the same
      # without Nix.
      mm0-c = system: mm0.packages.${system}.mm0-c.overrideAttrs (o: {
        postPatch = (o.postPatch or "") + ''
          sed -i -e 's/^#define THM_TRIE_SIZE (1 << 20)$/#define THM_TRIE_SIZE (1 << 22)/' \
                 -e 's/^#define TERM_TRIE_SIZE (1 << 16)$/#define TERM_TRIE_SIZE (1 << 22)/' \
                 -e 's/^#define STORE_SIZE (1 << 26)$/#define STORE_SIZE (1 << 29)/' \
                 -e 's/^#define INPUT_SIZE (1 << 29)$/#define INPUT_SIZE ((size_t)1 << 31)/' \
                 -e 's/^#define UNIFY_STACK_SIZE 256$/#define UNIFY_STACK_SIZE 65536/' \
            mm0-c/verifier_types.c
          grep -q '^#define THM_TRIE_SIZE (1 << 22)$' mm0-c/verifier_types.c
          grep -q '^#define TERM_TRIE_SIZE (1 << 22)$' mm0-c/verifier_types.c
          grep -q '^#define STORE_SIZE (1 << 29)$' mm0-c/verifier_types.c
          grep -q '^#define INPUT_SIZE ((size_t)1 << 31)$' mm0-c/verifier_types.c
          grep -q '^#define UNIFY_STACK_SIZE 65536$' mm0-c/verifier_types.c
          sed -i 's/^gcc main.c -O2/gcc main.c -mcmodel=medium -O2/' mm0-c/make.sh
          [ "$(grep -c -- '-mcmodel=medium' mm0-c/make.sh)" = 2 ]
        '';
      });
    in {
      packages = forAll (pkgs: system: {
        mm0-gpu = mm0-gpu pkgs;
        default = mm0-gpu pkgs;
        mm0-c = mm0-c system;
      });

      devShells = forAll (pkgs: system: {
        default = pkgs.mkShell {
          packages = [
            pkgs.cargo pkgs.rustc pkgs.rustfmt pkgs.clippy
            pkgs.perf
            pkgs.vulkan-tools
            # llvm-profdata matching rustc, for tools/build-pgo.sh
            pkgs.rustc.llvmPackages.llvm
            (mm0-c system)
          ];
          # for binaries built with cargo in this shell (outside NixOS, run
          # their GPU modes through nixGL as well)
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
        };
      });
    };
}
