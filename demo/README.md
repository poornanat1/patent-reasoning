# Demo

A frontend for reading the benchmark claim by claim: the claim, the passages the model was shown, each of the six variants' decisions against the examiner's, and every citation checked against the input.

It is a static site. The outputs are the ones the benchmark scored; nothing is generated in the browser.

```bash
cd demo
npm install
npm run dev        # http://localhost:5173
npm run build      # static files in demo/dist, servable from any path
```

Pages:

- **Introduction**: the purpose of the project, how it works in four steps, the five decisions and the six versions in plain words, and what was found.
- **Claims**: 96 held-out claims, filtered by set, by the examiner's decision, and by which variants got them right.
- **A claim**: switch between the six variants (keys `A` to `F`, or the arrow keys; `j` and `k` move between claims). Hover a limitation to see the passages it cites and the words they share. A link keeps the variant and the limitation: `#/claims/<id>?v=E&l=2`.
- **Results**: the benchmark on test and OOD with intervals, F1 by class, the evidence ablation, and cost.
- **Method**: the pipeline, a glossary, the six versions, and the limits of the numbers.

## Deploy

Live at https://demo-production-bd5feb9d.up.railway.app.

The `Dockerfile` builds the site and serves it with Caddy on `$PORT`. On Railway, from this directory:

```bash
railway up --service demo --path-as-root .
```

## Data

`public/data/` is written by `scripts/build_demo_data.py` from the generations and `docs/results/`:

```bash
G=configs/generation
uv run python scripts/build_demo_data.py A=$G/gpu_base_zero_shot.yaml B=$G/gpu_base_few_shot.yaml C=$G/gpu_base_gepa.yaml D=$G/gpu_sft.yaml E=$G/gpu_dpo.yaml F=$G/gpu_dpo_gepa_single.yaml
```

The 96 claims are a fixed random sample of test and OOD: the same number per decision class, at most two per application, drawn without looking at any variant's output.

## Stack

Vite, React and TypeScript, with no UI library. Routes are in the URL hash so the build works from a subpath. The typeface is Host Grotesk.
