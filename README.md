# Voiceify

**A template pipeline for fine-tuning an open LLM on your own writing and deploying it to Google Cloud,
on a Cloud Run GPU that scales to zero.** Fork it, point it at your text, and get an IAM-protected API
that rewrites anything in your voice. When nobody is calling it, no GPU is running and no GPU is billed.

| You bring | The template does | You end up with |
|---|---|---|
| Some of your own writing, a Google Cloud project and a Meta API key | Collects and cleans the text, builds training pairs, fine-tunes Gemma 4 on a VM that deletes itself, judges the result blind, deploys it | Your own fine-tuned weights, evidence of whether they are any good, and an IAM-protected `POST /v1/rewrite` |

What you would otherwise have to work out yourself:

- **Scale to zero, both services.** The vLLM model server and the API gateway run with
  `min-instances=0` and `max-instances=1`, so idle costs no compute and a runaway loop cannot order a fleet.
- **Training that cleans up after itself.** `just train` hunts for a free L4 across regions, fine-tunes with
  QLoRA, saves to your bucket and deletes the VM, with a hard time limit in case it forgets.
- **An honest evaluation.** Whole documents are held out, an LLM judge scores the base model, the tuned
  model and your originals, and a blind vote lets you find out whether you can recognise yourself.
- **IAM-protected by default.** Google checks the caller's identity before any container starts. Some stages do
  send text to other services: see [where your data goes](#where-your-data-goes).
- **One command per stage.** Everything is a `just` recipe over a typed Python CLI. The data stages also
  run as one ZenML pipeline.

The voice is the example. If your task is "text in, better text out" and you have good outputs, swap the
prompts in `pairs.py` and `prompting.py` and keep the rest.

## How it works

![Three stages: prepare your writing on your machine, fine-tune on a self-deleting GPU VM, and serve from two Cloud Run services that scale to zero](docs/architecture.svg)

The trick is in stage 4. You already have the good outputs, because you wrote them. An LLM rewrites each
passage as rough notes or neutral prose, and the model learns to go back the other way: rough in, you out.

![How the fine-tuning works, as a six-panel comic](docs/sft-story.svg)

The numbers in the comic come from one real run on about 90 passages. Yours will differ.

## Quickstart: no cloud, no keys

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```bash
git clone <this repository> voiceify
cd voiceify
just setup
just scrape && just features && just index
just search "things that broke quietly" -k 2
```

This uses the six short posts in `data/manual/`, written by someone who does not exist. They prove that the
pipeline runs. They will not teach a model much.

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

**Ask for GPU quota now.** New projects usually have none. You need one L4 for Compute Engine
(`GPUS_ALL_REGIONS` and the regional L4 quota) and one L4 without zonal redundancy for Cloud Run. Approval
can take a while, which makes it the slowest stage in the pipeline.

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

To edit either diagram, open `docs/architecture.excalidraw` or `docs/request.excalidraw` on [excalidraw.com](https://excalidraw.com)
and export it over the SVG.

The catch with scaling to zero is the cold start. The first request after a quiet spell takes minutes while
about 15 GB of weights load; later ones skip that. For an always-warm service, change `--min-instances` to 1
in the `deploy-model` recipe and accept paying for a GPU around the clock.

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

| Status | Meaning |
|---|---|
| 403 | the caller is not allowed |
| 413 | over 6,000 characters |
| 429 | over 120 requests a minute or 5,000 a day; see `Retry-After` |
| 502 | the model call failed |
| 503 | the queue is full; see `Retry-After` |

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

The main settings are in [`.env.example`](.env.example), and all of them are in
[`config.py`](src/voiceify/config.py).

## Development

```bash
just check   # what CI runs: hooks, lint, types, tests
```

Tests use the real embedding model and live public pages. Those that need the Meta API skip without a key, and
nothing in the suite touches Google Cloud. Coding agents should read [AGENTS.md](AGENTS.md).

Released under the [MIT License](LICENSE). Gemma and the other models have their own terms.
