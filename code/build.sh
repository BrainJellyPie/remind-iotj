#!/bin/sh
# compiles the two C libraries next to their sources
cd "$(dirname "$0")" || exit 1
gcc -O3 -march=native -ffast-math -shared -fPIC -o simcore.so simcore.c -lm
gcc -O3 -march=native -ffast-math -shared -fPIC -o theory.so theory.c -lm
