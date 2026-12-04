```bash
git submodule update --init ext/numerics ext/json
cmake -S plot -B build-plot -DNUMERICS_DIR="$PWD/ext/numerics"
cmake --build build-plot
./build-plot/michaelis_menten
./build-plot/oregonator
./build-plot/committor
```
