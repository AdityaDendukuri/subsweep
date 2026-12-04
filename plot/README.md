# Supplementary renderers

The companion paper repository generates the main numerical figures and the supplementary committor and factor-reuse figures with Matplotlib.

```sh
python3 siamart/figures/paper_figures.py
```

The Talbot accuracy and toggle-switch figures use the optional C++ renderers here. Install gnuplot to run them.

```sh
git submodule update --init ext/numerics ext/json
cmake -S plot -B build-plot
cmake --build build-plot --parallel
./build-plot/talbot_vs_fsp_laplacian
./build-plot/toggle_switch
```

They write `talbot_vs_fsp_laplacian.png` and `toggle_trajectories.png` to the working directory.

To regenerate the phage lambda figure, run `build-plot/phage_lambda` with the paper repository's `data/biological-networks/` as its working directory. It reads the three archived phage JSONs and writes `phage_lambda.png` there.
