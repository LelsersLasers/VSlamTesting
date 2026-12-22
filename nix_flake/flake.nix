{
  description = "VSlamTesting development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };

      mp-units = pkgs.stdenv.mkDerivation {
        pname = "mp-units";
        version = "2.5.0";
        src = pkgs.fetchFromGitHub {
          owner = "mpusz";
          repo = "mp-units";
          rev = "v2.5.0";
          hash = "sha256-HP5eq5NJIAsK3HuTwIvJgt5Y3gSMpmOng+/HDXBv0ZA=";
        };
        sourceRoot = "source/src";
        nativeBuildInputs = [ pkgs.cmake ];
        cmakeFlags = [
          "-DCMAKE_CXX_STANDARD=26"
          "-DMP_UNITS_API_CONTRACTS=NONE"
        ];
      };

      texlive-report = pkgs.texlive.combine {
        inherit (pkgs.texlive)
          scheme-small
          koma-script
          amsmath
          amsfonts
          mathtools
          booktabs
          tools
          float
          geometry
          microtype
          xcolor
          hyperref
          pgf
          algorithms
          algorithmicx
          siunitx
          lm
          ec
          etoolbox
          l3kernel
          l3packages
          latexmk;
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          gcc
          clang-tools
          cmake
          gnumake
          pkg-config
          opencv
          eigen
          imgui
          glfw
          libGL
          yaml-cpp
          onnxruntime
          mp-units
          texlive-report
          poppler-utils
        ];
      };
    };
}
