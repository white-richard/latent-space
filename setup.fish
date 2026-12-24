#!/usr/bin/env fish
set -e VIRTUAL_ENV

set latent_dir (dirname (status filename))
set project_dir $PWD

git submodule update --remote --recursive
git -C $latent_dir pull --recurse-submodules

uv sync --all-extras --project $latent_dir $argv
