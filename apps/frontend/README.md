# Frontend

SvelteKit 3 (Svelte 5, TypeScript, Tailwind CSS 4) web application. Users drag & drop one or more
mammograms (PNG/JPEG), which are sent to the backend for analysis. Positive results are shown with the
risk area highlighted in red over the image.

## Structure

```
src/
├── env.ts                              # Environment variable definitions
├── lib/
│   ├── api.ts                          # Backend client + response types
│   └── components/
│       ├── DropZone.svelte             # Drag & drop / file picker
│       └── MammogramResult.svelte      # Image + red risk area overlay + verdict
└── routes/
    ├── +layout.svelte                  # Page shell / header
    └── +page.svelte                    # Upload → analyzing → results flow
```

## Configuration

| Variable         | Default                 | Description                                   |
| ---------------- | ----------------------- | --------------------------------------------- |
| `PUBLIC_API_URL` | `http://localhost:8000` | Backend base URL, as reachable by the browser |

Copy `.env.example` to `.env` to override it locally.

## Running locally

Requires [bun](https://bun.sh) (provided by `nix develop` at the repo root). The backend must be running.

```sh
bun install
bun run dev
```

Then open <http://localhost:5173>.

## Scripts

| Command          | Description                   |
| ---------------- | ----------------------------- |
| `bun run dev`    | Start the dev server          |
| `bun run build`  | Production build              |
| `bun run check`  | Type-check with svelte-check  |
| `bun run lint`   | Prettier + ESLint checks      |
| `bun run format` | Format the code with Prettier |
