---
title: FitKoç
emoji: 🏋️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Turkish gym coach on a fine-tuned Qwen3-4B with real tools
---

# FitKoç

A Turkish gym and nutrition coach running on my fine-tuned Qwen3-4B (GGUF q4_k_m, llama.cpp on the free CPU tier). It calls real tools (exercise search, workout program, calorie calculator, meal plan) on a SQLite database.

Runs on 2 CPU cores, so the first answer takes about a minute and later ones 15–30 seconds.

Code: [fitkoc-app](https://github.com/foqunty/fitkoc-app) · Training & evaluation: [fitkoc-finetune](https://github.com/foqunty/fitkoc-finetune)
