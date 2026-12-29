# AI Chat Assistant (React + Vite + Netlify Functions)

Web version of the Module 03 AI Chat Assistant built with **React**, **Vite**, and a **Netlify Function** backend calling the **OpenAI Responses API**. Your `OPENAI_API_KEY` stays strictly server-side inside the Netlify Function and is never exposed to the browser.

## Features

- **Serverless OpenAI Responses API proxy** (`netlify/functions/chat.mjs` → `/.netlify/functions/chat`)
- **Model selector** with standard (`gpt-4.1*`, `gpt-4o*`) and reasoning (`gpt-5*`) models
- **Parameter awareness**: switches between `Temperature` and `Reasoning Effort` automatically
- **Response formats**: Standard Text, JSON Object, and Structured JSON (`answer`, `summary`, `key_points`, `confidence`)
- **System prompt presets** + custom instructions
- **Live token usage & estimated cost tracking** per message and per session
- **Safe Markdown rendering**, code copy buttons, interactive Structured JSON card view + raw toggle, JSON chat export, and API connection probe

## Project Structure

```text
netlify-app/
├── index.html
├── netlify.toml
├── package.json
├── vite.config.js
├── netlify/functions/chat.mjs   # Serverless OpenAI Responses API handler
├── src/
│   ├── App.jsx
│   ├── main.jsx
│   ├── styles.css
│   ├── data/models.js           # Shared model catalog, presets, schema & pricing
│   ├── lib/chatApi.js           # Frontend fetch wrapper
│   └── components/
│       ├── ChatMessage.jsx
│       └── Sidebar.jsx
└── tests/chat.test.mjs          # Offline Node test suite for the function
```

## Local Development

1. Install dependencies:
   ```bash
   cd netlify-app
   npm install
   ```
2. Copy `.env.example` to `.env` inside `netlify-app/` and set your real `OPENAI_API_KEY`:
   ```env
   OPENAI_API_KEY=sk-your-real-key-here
   OPENAI_MODEL=gpt-4.1-mini
   ```
   > Never prefix secrets with `VITE_`. Vite exposes `VITE_*` variables to client-side code.
3. Run the frontend and Netlify Function together using the Netlify CLI:
   ```bash
   npx netlify-cli dev
   ```
   Then open `http://localhost:8888`. (Running plain `npm run dev` serves only the Vite UI without `/.netlify/functions/chat`.)

## Verification

```bash
npm run test:function
npm run build
```

## Deploying to Netlify

1. Push the repository to GitHub (confirm `.env` is ignored by Git).
2. Import the repository in Netlify and set:
   - **Base directory**: `netlify-app`
   - **Build command**: `npm run build`
   - **Publish directory**: `dist`
   - **Functions directory**: `netlify/functions`
3. Under **Site configuration → Environment variables**, add:
   - `OPENAI_API_KEY` (your OpenAI secret key)
   - `OPENAI_MODEL` (optional, defaults to `gpt-4.1-mini`)
4. Deploy!
