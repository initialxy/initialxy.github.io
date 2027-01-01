---
layout: post
author: initialxy
title: "My Local AI Setup Year In Review"
description: "A review of the current state of local AI and my personal setup"
category: "Discussion"
tags: [MachineLearning, LLM, LoRA]
---
{% include JB/setup %}

2026 has been a big year for running local AI on consumer hardware. I want to quickly talk about my current setup on my specific hardware and my opinions on the capabilities of local AI models. This year, I feel we've finally reached positive productivity with local AI models that can run on my hardware with reasonably good performance. I'm a believer in private, local, offline AI that runs on consumer hardware. Not only for data privacy and ownership reasons, but also I feel AI is only economical when it is efficient enough to run on reasonable hardware that is distributed to consumer's hands. This is why I strictly use open weight models at home for my hobby.

At work, we are effectively forced to adopt AI for everything, just like every company these days. I'm not against AI use, as I adopted AI as a coding tool. I subscribe to [Linus Torvalds's guidance](https://www.techradar.com/pro/linux-rules-on-using-ai-generated-code-copilot-is-ok-but-humans-must-take-full-responsibility-for-the-contribution) that human author is still fully responsible for their code. However I do find annoyance in being forced to use AI in applications where I don't think it is sensible and then being pushed to deliver a target that neither measures productivity output nor based in reality.

Regarding generative image and video AI, I *really* don't want to get into this debate of whether AI art should be considered art or its issues around copyrights. I will leave it to the wider community to reach a consensus. I want to emphasize that I play with these only as a personal hobby. For this reason, I follow a strict policy of never releasing any of my training samples nor results. In the past, I've written some technical posts around these, but I deliberately withheld outputs.

With that, let's do a quick walk through of my setup at the end of 2026.

<div class="preview_img_1" markdown="1">

![Title Card](/static/images/2026-12-31-my-local-ai-setup-year-in-review/title_card.png)

</div>

<!--more-->

## My Hardware

With my opinions out of the way, here is what my hardware looks like, on which this post is heavily pivoted on.

| Component | Model |
| --- | --- |
| CPU | AMD Ryzen 7 9800X3D |
| GPU | AMD Radeon RX 7900 XTX 24GB VRAM |
| RAM | 64GB of DDR5 6000 MHz |
| OS | Arch Linux |

Of course, of which, my GPU with 24GB of VRAM matters the most, but recently there's a lot of progress being made to run MoE models with expert layer streaming and still delivering good performance. On the Nvidia camp, [Basalt](https://github.com/jesdga95/basalt) has become a community favorite, unfortunately it relies on Nvidia's NVFP4 units, which I don't have. So it won't be discussed here. I also won't be covering large models that have no hope of fitting into my machine.

## LLM

I've been following the LLM scene for the past few years. In the beginning when ChatGPT 3.5 became popular, everyone raved about its coding capabilities, but in my opinion, it only produced negative productivity. In other words, it would be quicker for me to code than handing it to AI and then having to fix its code later. I feel the first model that produced positive productivity was Claude 3.5 Sonnet, and progress has been made steadily then. On the local side, I've been experimenting with local models with my github project over time and had some brief writings about them.

| Model | Project |
| --- | --- |
| [Devstral](https://mistral.ai/news/devstral/), [Qwen 3 Coder](https://huggingface.co/collections/Qwen/qwen3-coder) | [initialxy-points](https://github.com/initialxy/initialxy-points) |
| [Qwen 3.5](https://huggingface.co/collections/Qwen/qwen35) | [initialxy-scraper](https://github.com/initialxy/initialxy-scraper) |
| [Qwen 3.6](https://qwen.ai/blog?id=qwen3.6) | [initialxy-video-clipper](https://github.com/initialxy/initialxy-video-clipper) |
| [Qwen 3.8](https://huggingface.co/collections/Qwen/qwen38), [Qwen 4](https://huggingface.co/blog/qwen4) | [initialxy-dashboard-neo](https://github.com/initialxy/initialxy-dashboard-neo) |
| [Muse Glimmer 1.5](https://huggingface.co/collections/meta-models/muse-glimmer-15), [Mistral 5 Nano NemoChonk Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | [initialxy-text](https://github.com/initialxy/initialxy-text) |

I'd say that Qwen 3.5 35B was the first model that produced marginally positive productivity such that it didn't just bork my code. If you look at my thoughts on [initialxy-points](https://github.com/initialxy/initialxy-points/blob/main/README.md), you can see my frustrations. Not only did Devstral and Qwen 3 Coder have a hard time just making tool calls, they produced code so bad that most of it had to be toss out. I did not want to give credit to AI on that project. Since then, local AI has progressed *a lot* this year. I'd say the first model that gave me a somewhat vibe coding experience was Qwen 3.8 27B. Of course, I need to define what "vibe coding" I mean in here. I was able to prompt the AI to write some code and having to review its code and expect it to work, at least on a micro level. On a macro level, I still had to work with AI on careful planning and brief code review on the overall implementation quality. Today, I have Qwen 4, Muse Glimmer 1.5 and Mistral 5 Nano setup on my computer. They are at a level where I don't really need to look at the code any more, however I still need to operate at an altitude of abstraction somewhere in-between "Markdown engineering" and reading code. This means careful planning with as much details as possible, architecture review, code structure analysis and directions. The AI models still tend to create fairly spaghetti code if left unguided. I feel there are two issues with these models:

* When it works on a task, the AI tends to be fairly tunnel-visioned. In other words, it tries to make something work with the most obvious straightforward solution, while cutting through established abstractions.
* These models just don't seem to be holding themselves at high enough standards. For example, they'd take a screenshot, look at it, and say "Looks good to me", while half of the screen is completely messed up and certainly does not comply with design mocks that I provided.

To be fair, even the frontier models that I use at work such as Astra 6.3 and Opus 5.5 suffer from similar issues, though to a lesser degree. I feel part of it can be fixed by a system prompt and harness, which obviously goes a long way. This will be an interesting point of exploration for the upcoming year.

Overall, even with local models, I feel we have reached a point where coding investment became low enough that reinventing the wheel to create your own custom tooling is justifiable. This has become a recurring theme this year and will only escalate next year. For instance, I created initialxy-text, which I'm using to write this blog post, as my personal text editor that does exactly what I want and nothing more. The motivation came about because I was using [VS Code](https://code.visualstudio.com/) as both a plain text editor as well as an IDE for a lot of years. But when my machine is being loaded by local AI, VS Code choked *hard*. It could barely even open a Markdown Preview. So I explored some of my old favorites like [gedit](https://gedit-text-editor.org/) and [geany](https://www.geany.org/). But neither of them did what I wanted nor behaved in a way that I liked. So I decided to just make my own from scratch, which in the old days would have been frowned upon for reinventing the wheel big time. Back in the days, you'd normally fork an existing project like gedit and customize it to make it how you liked it. But these days, the actual coding can be done so quickly and easily that the investment is worth it. By the way, I still use vim, but terminal text editors can't render Markdown very well, and since a lot of my work is just reading Markdown these days, terminal text editors are out of the question. If you look at the wider community, near the end of this year *tons* of LLM inference engines popped up almost every day, specialized optimizations on a specific hardware that the author had for a specific model that the author wanted to run. (We will talk about that below) Not to mention tons of harnesses, where it looks like everyone is just making their own harness. I feel we are moving towards a time when you just make your own custom-fit tooling without looking back.

## Inference Engines

Like I already discussed above, we saw absolutely *tons* of inference engine this year, and we are moving towards a trend where an engine is built and optimized for a specific hardware, specific model and even specific quant. [llama.cpp](https://github.com/ggml-org/llama.cpp) is still thriving as a general purpose engine, and surely it still has its purpose. But you could squeeze a lot of performance out of specialized engines, especially on the MoE front, where expert layers can be offloaded to system RAM then streamed fairly efficiently. llama.cpp introduced expert layer streaming recently, which I tested it out, but it's still significantly behind something like [Strata](https://github.com/niko1221/strata). Here is the list of engines I tried:

| Engine | Comment |
| --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | The GOAT |
| [llama-cpp-rdna-bootsts](https://github.com/stew675/llama-cpp-rdna-boosts) | Optimization for RDNA cards on llama.cpp. While in my unscientific measure, it does seem to be a bit faster (about 5% to 10%), but not enough to justify keeping it applied over mainline llama.cpp |
| [Strata](https://github.com/niko1221/strata) | Specialized engine for MoE models, but supports only a handful of them. Significant performance improvement over llama.cpp even with llama.cpp's expert layer streaming carefully benchmarked and tuned. |
| [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) | Optimization for RDNA3 cards (like mine) on top of Strata. I saw significant performance improvements. |
| [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) | RX 7900 XTX optimized engine. It only supports a set of specific models, their variants and quants. But I did get good performance out of it |
| [Radiance](https://codeberg.org/StillDeadcode/radiance) | This is the one folks, on [r/ROCm](https://www.reddit.com/r/ROCm/) raves about. While its performance is good, but didn't beat the ones above |

As of writing, I have three models ready on my computer, each running a different engine.

| GGUF | engine |
| --- | --- |
| [Muse-Glimmer-1.5-30B-UD-Q5_K_M](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf?download=true) | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| [NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf?download=true) | [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) |
| [Qwen4-35B-A3B-UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf?download=true) | [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) |

The reason why I have three engines is because each engine only supports a small set of very specific quants, but I wanted something different. For instance, Pyroclast support Q4 quant of a uncensored version of Muse Glimmer 1.5, but I wanted to test the original model at Q5. (Yes I'm aware Muse Glimmer 1.5's official 4bits quant went through Quantization-Aware Distillation, making it on the same level as Q5, but I wanted to test Q5.) I got Muse Glimmer 1.5 to tune its own settings with llama.cpp and it wrote a benchmark script to help find the optimal settings. It couldn't run the benchmark on its own, because llama.cpp was consuming all of the system resource, so I had to run it and pass the results back. llama-bench didn't work, because a lot of the parameters weren't available to llama-bench. When I optimized the settings on llama.cpp, I was able to get about 1k prompt processing (pp) and 50 to 120 token generation (tg), which I'm happy with. Pyroclast got a bit higher, but wasn't enough of a difference. I also tested Radiance, which gave me about the same performance. So I'm sticking with llama.cpp on this. NemoChonk runs at about 180 tg on Pyroclast, which is very good. Pyroclast didn't print pp, so I don't have the number. Qwen 4 runs at 6000 pp and 180 tg on Strata-rdna3, which I'm also pretty happy with. Here is my launch script for reference.

```bash
#!/bin/bash

# ── Launch commands ───────────────────────────────────────────────
# Add new commands here as: name='command'
# They become available as: ./llamacppstart --<name>

muse='cd /home/initialxy/git/llama.cpp/build/bin && ./llama-server -a muse -m /home/initialxy/ML/llm/models/muse/Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --mmproj /home/initialxy/ML/llm/models/muse/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf -md /home/initialxy/ML/llm/models/muse/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -ngl 999 -ngld 999 -fa on --jinja -c 262144 -ctk q8_0 -ctv q8_0 --temp 1.0 --top-p 0.95 --top-k 64 --no-mmproj-offload --fit off -np 1 --spec-type draft-dflash2,ngram-mod --spec-draft-n-max 5 --spec-ngram-mod-n-max 15 --spec-ngram-mod-n-min 1 --spec-ngram-mod-n-match 16 -b 2048 -ub 1024'

qwen4='cd /home/initialxy/git/Strata-data && ./run-qwen4-q6_k_xl.sh'

nemochonk='cd /home/initialxy/git/Pyroclast && ./run.sh serve --model /home/initialxy/ML/llm/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --eyes /home/initialxy/ML/llm/models/nemochonk/mmproj-nemochonk-BF16.gguf --draft /home/initialxy/ML/llm/models/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --ctx 262144 --reserve 1.5'

# ── Default command (used when no --flag is given) ───────────────
DEFAULT="muse"

# ── Resolve which command to run ─────────────────────────────────
CMD_NAME="${DEFAULT}"

if [[ $# -gt 0 ]]; then
    CMD_NAME="$1"
    # Strip leading dashes
    CMD_NAME="${CMD_NAME#--}"
fi

# Check if the requested command exists
if [[ -z "${!CMD_NAME+x}" ]]; then
    echo "Unknown launch command: $CMD_NAME" >&2
    echo "Available commands:" >&2
    for key in muse qwen4 nemochonk; do
        echo "  --${key//_/-}" >&2
    done
    exit 1
fi

eval "${!CMD_NAME}"
```

A trend I'm seeing these days is that you are expected to just use AI to help you build, install, optimize a lot of things. For instance Strata-rdna3 just straight up tell you to use an AI to follow instructions and get it to work. While it does do some benchmarking for you to find your optimal settings, I miss the days when you just run a build command.

## Harness

In the beginning of this year, I was using IDE integrated harnesses like [Roo Code](https://roocode.org/). However over the course of the year, it feels like IDEs as a whole just fell out of favor. At work, I only launch IDE to connect to debugger for AI to use, or if I really wanted to read some code to get to the bottom of something. It's pretty rare to even touch an IDE recently. Looks like the whole industry is moving to TUI for some reason. I'm not complaining, I like the terminal. I moved to [OpenCode](https://opencode.ai/), then to [nanocoder](https://github.com/nano-collective/nanocoder) (for which, I made a [small contribution](https://github.com/Nano-Collective/nanocoder/issues/415)), and finally landed on [pi.dev](https://pi.dev/). In the second half of the year, it feels like harnesses also exploded. The new trend appears to be just make your own harness. Again, reinventing the wheel is now cheap, so you can just make it exactly the way you like. 

## Local Image and Video Generation

For Anime image generation, I've been using [Anima](https://huggingface.co/circlestone-labs/Anima) without fine-tuned checkpoints. Specifically, I've been using Anime Turbo 1.1 instead of 1.2, which I had a hard time getting good results. For inference, I use [forge-neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo), which in my opinion still has the best inpainting and img2img workflow. I use [kohya_ss](https://github.com/bmaltais/kohya_ss) for its LoRA training, which works fairly well. One thing to note is that forge-neo defaults LoRA to 8 bits. Changing it to 16 bits improves its quality noticeably.

For realistic image generation, I've been using [MOSS Image](https://github.com/openmoss/moss-image). However I wasn't able to get good results out of forge-neo. So I've been sticking with [ComfyUI](https://comfy.org/) for generation. My issue with ComfyUI is that its inpainting and img2img is difficult to work with. So I built my own [custom workflow](/static/files/2026-12-31-my-local-ai-setup-year-in-review/image_moss_image_unified.json) to make it a bit easier. It's not as easy as forge-neo, but the trick is that you can right click on the output image and click copy, then ctrl + v into the input image on the left. Right click on it and select "Open in MaskEditor" to create inpaint mask. I use [Fizgig](https://github.com/shootthesound/Fizgig) for LoRA training, but I had to disable its recently introduced Element boost and Clean-end share, which did not give me good results.

![Inpaint](/static/images/2026-12-31-my-local-ai-setup-year-in-review/inpaint.jpg)

For video generation, [Minimax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) is the obvious choice. I started with [Wan 2.2](https://github.com/Wan-Video/Wan2.2) then moved to [LTX 2.3](https://huggingface.co/Lightricks/LTX-2.3) and ended this year on MiniMax H3. On my RX 7900 XTX, I'm able to generate 10s 0.5mp video at 6 steps in about 3 minutes. One of the issues that's been a challenge for video generation has been generating longer videos without quality degeneration. I feel it has been more-or-less solved with good results by [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite). I've made some minor edits to its [Comfy workflow](https://github.com/roycho87/geiru_context_suite/blob/main/example_workflows/workflows_with_boring_names/default_geiru_context_degradation_protection_workflow.json) to work properly on my AMD GPU, and it works fairly well. Again, I used Fizgig for LoRA training on MiniMax H3, and it worked pretty well out of the box. I prefered to use my own video clipping tool [initialxy-video-clipper](https://github.com/initialxy/initialxy-video-clipper) for clipping training samples, as I did not find Fizgig's own tool to be sufficient. Specifically, MiniMax H3 requries exact number of frames at an exact framerate, which posed some challenges. I found it easier to use my own tool that could generate exact number of frames, then use ffmpeg to bulk scale it to the exact frame rate.

Lately, there has been some concerns around telemetry from ComfyUI, so I made a wrapper script that would sandbox ComfyUI from accessing network altogether. It would launch a sandboxed Chrome browser as well that can only access the localhost ComfyUI server, but unable to reach out to the rest of the network. This way browser based telemetry would be fully blocked too.

```bash
#!/bin/bash

# Sandboxed ComfyUI + browser in one private network namespace.
# The server has no incoming/outgoing network access; chrome talks to it
# over loopback and reaches the desktop via X11 unix sockets.

PORT=8188

unshare -Urn bash -c '
ip link set lo up
PORT=$1
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 venv/bin/python main.py --offline --use-flash-attention --enable-dynamic-vram --port "$PORT" &
SERVER=$!
trap "kill $SERVER 2>/dev/null" EXIT
for i in $(seq 1 300); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/system_stats" && break
    sleep 1
done
# Chrome runs in a nested user namespace as a non-root uid so its own
# sandbox stays enabled; it stays inside the same network namespace.
python3 - "$PORT" <<'"'"'EOF'"'"'
import ctypes, os, sys
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.unshare(0x10000000)  # CLONE_NEWUSER
open("/proc/self/setgroups", "w").write("deny")
open("/proc/self/gid_map", "w").write("1000 0 1")
open("/proc/self/uid_map", "w").write("1000 0 1")
port = sys.argv[1]
os.execv("/usr/bin/google-chrome-stable", [
    "google-chrome-stable",
    f"--app=http://127.0.0.1:{port}",
    f"--user-data-dir={os.getcwd()}/.chrome-comfy",
    "--no-first-run",
    "--no-default-browser-check",
])
EOF
' _ "$PORT"
```

You may have noticed that in the past, I wrote blog posts like [this](/lesson/2023/02/01/training-stable-diffusion-concept-with-lora-on-amd-gpu) specifically to work around challenges with AMD hardware in this space. This is no longer significant challenge today. AMD seems to have put in good amount of effort into porting most of the libraries to ROCm that most tools could work without much issue. Notably, [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes/releases/tag/0.51.0) now supports ROCm out of the box, [xformers](https://github.com/facebookresearch/xformers) can be installed from AMD's [nightly build](https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.4/), [Flash Attention 2](https://github.com/Dao-AILab/flash-attention) can be built and install following [AMD's guide here](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/model-acceleration-libs.html). On top of that, most tools just officially supports AMD GPU as first-party citizen. I haven't had real blockers with AMD for most of 2026, which is great news, because I really *don't* want to write another one of those AMD-specific workaround posts again. 