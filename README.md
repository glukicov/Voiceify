<div align="center">

# Voiceify

<h3>Fine-tune an open LLM on your own writing.<br>Deploy it to Google Cloud on a GPU that scales to zero.</h3>

[![CI](https://github.com/glukicov/Voiceify/actions/workflows/ci.yml/badge.svg)](https://github.com/glukicov/Voiceify/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Gemma 4](https://img.shields.io/badge/model-Gemma%204-8E75B2?logo=googlegemini&logoColor=white)](#fine-tune)
[![Cloud Run: scales to zero](https://img.shields.io/badge/Cloud%20Run-scales%20to%20zero-4285F4?logo=googlecloud&logoColor=white)](#deploy-scaling-to-zero)
[![Website](https://img.shields.io/badge/author-website-1abc9c)](https://lukicov.com)

**[Quickstart](#quickstart-no-cloud-no-keys) · [Your writing](#use-your-own-writing) · [Fine-tune](#fine-tune) · [Deploy](#deploy-scaling-to-zero) · [API](#call-the-api) · [Your data](#where-your-data-goes) · [Costs](#what-it-costs-and-how-to-stop-it)**

</div>

![Three stages: prepare your writing on your machine, fine-tune on a self-deleting GPU VM, and serve from two Cloud Run services that scale to zero](docs/architecture.svg)

<p align="center"><i>The whole template. The GPUs exist only while they are training or serving.</i></p>

Fine-tuning a small model is the easy bit. The rest is where the weekends go: building a dataset, finding a free
GPU, checking the result is any good, and serving it without paying for a GPU that sits there all night
waiting for you 😅.

Voiceify is a template for the lot. Point it at your writing and you get your own fine-tuned Gemma 4 behind an
IAM-protected API that rewrites anything in your voice:

```bash
just pipeline                     # scrape, clean, build training pairs, upload
just train google/gemma-4-E4B-it  # QLoRA on an L4 VM that deletes itself
just pull google/gemma-4-E4B-it   # bring back the test outputs
just judge                        # is it any good? ask a judge
just blind && just vote           # then ask yourself, blind
just build                        # container images
just deploy-model                 # vLLM on a Cloud Run GPU, min instances 0
just deploy-gateway               # the API in front of it
```

## Why use it

| What you get | How it works |
|---|---|
| **Scales to zero** | The model and the API both run with no minimum instances and a maximum of one. Idle costs no compute, and a runaway loop cannot order a fleet. |
| **Cleans up after itself** | `just train` hunts for a free L4 across regions, trains, saves to your bucket and deletes the VM. A hard time limit covers the day it forgets. |
| **Tells you the truth** | Whole documents are held out. An LLM judge scores the base model, the tuned model and your originals, then a blind vote finds out whether you can recognise yourself. |
| **Locked down** | Google checks who is calling before any container starts, and each job has its own narrow service account. |
| **One command per stage** | `just` recipes over a typed Python CLI. The data stages also run as one ZenML pipeline. |

> [!TIP]
> The voice is only the example. If your task is "text in, better text out" and you have good outputs, swap the
> prompts in `pairs.py` and `prompting.py` and keep the rest.

## Quickstart: no cloud, no keys

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```bash
git clone https://github.com/glukicov/Voiceify.git
cd Voiceify
just setup
just scrape && just features && just index
just search "things that broke quietly" -k 2
```

This uses six short posts written by someone who does not exist. They prove that the pipeline runs. They will not
teach a model much. To start your own, press **Use this template** or fork the repository.

## How it learns your voice

You already have the good outputs, because you wrote them. An LLM rewrites each passage as rough notes or neutral
prose, and the model learns to go back the other way: rough in, you out.

![How the fine-tuning works, as a six-panel comic](docs/sft-story.svg)

<p align="center"><i>The numbers come from one real run on about 90 passages. Yours will differ.</i></p>

## Use your own writing

1. Delete the samples in `data/manual/`.
2. List your links in `data/scrape_links.json` and set `user_full_name`. There are crawlers for Medium,
   LinkedIn posts, X posts, GitHub READMEs and ordinary web pages.
3. For anything that will not scrape, add a Markdown file to `data/manual/` with the same front matter as
   the samples, and list its link too. A manual copy always wins over the network.
4. Re-run the stages. Delete `artifacts/` first if you had run the samples.

Use text you wrote and have the right to train on. Aim for at least 50 passages of a paragraph or more:
variety helps more than volume, and one long thesis will happily drown out everything else.

> [!WARNING]
> **`data/` is tracked by git.** In a public fork, committing your corpus or your link list publishes it. Keep
> the fork private, or add `data/manual/` and `data/scrape_links.json` to `.gitignore` and run
> `git rm --cached` on them first. Trained weights can repeat passages too, so think before sharing those.

## Build the training set

```bash
cp .env.example .env
```

Set `META_API_KEY` in `.env`. The client speaks the OpenAI chat format, so another provider should work if you
also change `META_BASE_URL` and the two model ids (only Meta has been tested). The passages you train
on are sent to that API.

```bash
just pairs --limit 3   # a cheap look before paying for the rest
just pairs             # resumable: only new passages cost calls
just datasets
just nb                # browse the corpus in marimo
```

## Set up Google Cloud

You need a project with billing, the [gcloud CLI](https://cloud.google.com/sdk/docs/install), and `jq`.

```bash
gcloud auth login
gcloud auth application-default login
```

Set `APP_GCP_PROJECT_ID` and `APP_GCS_BUCKET` (a globally unique name) in `.env`, then:

```bash
just gcp-setup
```

It enables the APIs and creates a bucket, an image repository and one narrow service account per job. The
training VM's account can write to the bucket and delete VMs named `voiceify-*`, and nothing else. Read
[`scripts/gcp_setup.sh`](scripts/gcp_setup.sh) first anyway; it is short. A project of its own is a good idea.

> [!IMPORTANT]
> **Ask for GPU quota now.** New projects usually have none. You need one L4 for Compute Engine
> (`GPUS_ALL_REGIONS` and the regional L4 quota) and one L4 without zonal redundancy for Cloud Run. Approval can
> take a while, which makes it the slowest stage in the pipeline.

## Fine-tune

```bash
just pipeline                       # stages 1-5, then upload to the bucket
just train google/gemma-4-E4B-it 6  # smoke run on 6 examples
just train google/gemma-4-E4B-it    # the real thing
just watch VM_NAME ZONE             # follow it until it deletes itself
just pull google/gemma-4-E4B-it     # generations and metrics
```

`just train` uses one epoch. In the runs behind this plot, a second epoch kept improving the training loss
and made the held-out loss worse every time, by 4 to 14%. That is memorising, not learning.

![Training loss keeps falling while held-out loss rises in the second epoch](docs/plots/training-vs-heldout-loss.png)

## Find out if it worked

```bash
just judge               # LLM judge: base, tuned and your originals
just blind && just vote  # you vote blind, then reveal
```

Do the blind vote. The judge is quick, but it has never met you.

## Deploy, scaling to zero

```bash
just build             # vLLM and gateway images, on Cloud Build
just deploy-model      # the fine-tuned model on one L4
just deploy-gateway    # the IAM-protected API in front of it
just rewrite "We are pleased to announce that the meeting has been moved to Thursday."
```

![One request: Google checks identity, the gateway and the GPU model wake up, the rewrite comes back, and both return to zero when idle](docs/request.svg)

> [!NOTE]
> The catch with scaling to zero is the cold start. The first request after a quiet spell takes minutes while
> about 15 GB of weights load; later ones skip that. For an always-warm service, change `--min-instances` to 1 in
> the `deploy-model` recipe and accept paying for a GPU around the clock.

To serve the model in another region, set `MODEL_REGION` in `.env`.

## Call the API

`POST /v1/rewrite` with `{"text": "..."}` returns `{"text": "...", "model": "...", "exemplars": 2}`.

For a bot, create a key that can do nothing except call the gateway:

```bash
just caller-key
export VOICEIFY_URL=https://YOUR-GATEWAY-URL
export VOICEIFY_KEY_FILE="$HOME/.config/voiceify/caller-sa.json"
uv run --script scripts/voiceify_client.py "Some neutral text."
```

If the bot's tools time out before a cold start finishes, submit and poll instead:

```bash
handle=$(printf '%s' 'Some neutral text.' | uv run --script scripts/voiceify_client.py start -)
uv run --script scripts/voiceify_client.py result "$handle"
```

<details>
<summary><b>Error codes</b></summary>

| Status | Meaning |
|---|---|
| 403 | the caller is not allowed |
| 413 | over 6,000 characters |
| 429 | over 120 requests a minute or 5,000 a day; see `Retry-After` |
| 502 | the model call failed |
| 503 | the queue is full; see `Retry-After` |

</details>

## Where your data goes

Access control and data location are different things. The API only answers callers you allow, but your text
does visit other services:

| Service | What it receives or keeps |
|---|---|
| Meta API | Your passages, to build pairs. Your held-out originals and the models' rewrites, to judge them. Incoming text too, if you deploy with `just deploy-gateway meta` |
| Vertex AI (EU) | Incoming text, drafts and examples of your writing, only if you turn on the Gemini editor |
| Cloud Storage | Training sets, retrieval index, generations, training logs and weights |
| Cloud Logging | Text lengths, timings and errors. Callers appear as "caller 1", their position in the allow-list, not by email. The text itself is not logged |

Nothing in the bucket expires by itself, and Cloud Storage keeps deleted objects for a further 7 days unless you
change its soft-delete policy. Cloud Logging keeps application logs for 30 days by default. To forget a
document, delete it from `data/` and `artifacts/`, rebuild, upload again, and retrain: the old weights have
already read it.

IAM mode trusts Cloud Run to have checked each token's signature. Do not host the gateway anywhere else in
that mode.

## What it costs, and how to stop it

`just billable` lists the VMs, services, images and storage this project has in your account.

- **Training:** one L4 VM while it runs, capped at 3 hours by `APP_GPU_MAX_RUN_HOURS`.
- **Serving:** GPU time from cold start until the idle instance shuts down.
- **Always there:** storage for weights and images. Small, but not zero, unlike the GPUs.
- **Elsewhere:** Meta API calls for pairs and judging.

Set a budget alert. Deleting the Cloud Run services does not delete your data or weights. To remove everything, delete the project if it holds nothing else. Otherwise delete the
two Cloud Run services (`voiceify` and `voiceify-model`), the `voiceify` Artifact Registry repository, the five
`voiceify-*` service accounts, the `voiceifyVmDeleter` role and the bucket. The bucket holds your weights.

## Going further

<details>
<summary><b>Harder inputs, a Gemini editor, a bigger model and DPO</b></summary>

- **Harder inputs.** `just run register-datasets artifacts/candidates/my-voice` adds chat, forum, hype and
  formal versions of each passage, which helps when real inputs are messier than notes. Then run
  `just run publish-candidate my-voice` and
  `just run train --model google/gemma-4-E4B-it --candidate my-voice --epochs 1`. The weights land in a
  timestamped folder; deploy one with
  `just weights_prefix=candidates/my-voice/runs/gemma-4-e4b-it/TIMESTAMP/merged deploy-model`.
- **A Gemini editor.** A small model drops facts. `just source_editor=gemini-4-carbon deploy-gateway` has
  Gemini plan the rewrite, your model write three drafts, and Gemini pick or repair one. It is slower, adds
  Vertex AI charges, and sends the request text and examples of your writing to Vertex AI. It learns from rough and formal examples, so build a `register-datasets` candidate first
  and copy its `datasets/` and `index/` folders to `gs://BUCKET/serving/`.
- **A bigger model.** `just train google/gemma-4-12B-it`, then
  `just deploy-model gemma-4-12b-it bitsandbytes` to squeeze it onto an L4.
- **Preference tuning.** `jobs/preference.py` continues a run with DPO. In the example run it removed slang
  and invented facts, so it is not the default.

</details>

The main settings are in [`.env.example`](.env.example), and all of them are in
[`config.py`](src/voiceify/config.py).

## Contributing

Issues and pull requests are welcome. `main` only takes pull requests that pass CI.

```bash
just check   # what CI runs: hooks, lint, types, tests
```

Tests use the real embedding model and live public pages. Those that need the Meta API skip without a key, and
nothing in the suite touches Google Cloud. Coding agents should read [AGENTS.md](AGENTS.md).
To edit a diagram, open its `.excalidraw` file from `docs/` on [excalidraw.com](https://excalidraw.com) and export it
over the SVG.

---

<div align="center">

If this saves you a weekend, a ⭐ helps other people find it.

**[More projects and writing on my website](https://lukicov.com)**

<sub>Released under the <a href="LICENSE">MIT License</a>. Gemma and the other models have their own terms.</sub>

</div>
