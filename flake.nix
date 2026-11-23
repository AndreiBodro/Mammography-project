{
  description = "MIRPR group 2 - breast cancer detection";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (
        pkgs:
        let
          pythonEnv = pkgs.python314.withPackages (
            ps: with ps; [
              # AI: data, training and the HOG + SVM baseline
              torch
              torchvision
              transformers
              huggingface-hub
              scikit-learn
              scikit-image
              joblib
              numpy
              pillow
              matplotlib
              jupyterlab
              ipykernel

              # Backend
              fastapi
              python-multipart
              uvicorn
            ]
          );
        in
        {
          default = pkgs.mkShell {
            packages = with pkgs; [
              # Frontend
              bun
              nodejs

              # Python with every library the AI notebooks and the backend import
              pythonEnv
              uv
              ruff

              # Containers (the daemon must be enabled in the NixOS system config)
              docker-client
              docker-compose
            ];

            env = {
              # Make uv use the nix-provided interpreter instead of downloading one
              UV_PYTHON = "${pkgs.python314}/bin/python3.14";
              UV_PYTHON_DOWNLOADS = "never";
            };
          };
        }
      );

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
