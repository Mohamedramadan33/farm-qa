# syntax=docker/dockerfile:1
# Farm QA Audit - React (Vite) console + Express API (server.ts)
#
#   docker build -t farmqa-web .
#   docker run --rm -p 3000:3000 --env-file .env farmqa-web
#
# NODE_ENV=production makes server.ts serve the compiled dist/ bundle.
# Node 24 is used for the Firebase-free but modern toolchain (tsx, Vite 6);
# Node 22 also works.

FROM node:24-slim

ENV NODE_ENV=production \
    PORT=3000

WORKDIR /app

# curl is only used by HEALTHCHECK.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY . .
RUN npm run build

RUN useradd --create-home --uid 1000 app \
    && chown -R app:app /app
USER app

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/" || exit 1

CMD ["npx", "tsx", "server.ts"]
