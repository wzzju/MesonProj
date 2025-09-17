#!/bin/bash

# pip install meson ninja

meson setup build
meson compile -C build
# meson install -C build
