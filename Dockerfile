# Python 3.13 to match the version this was developed on.
FROM python:3.13-slim

# Fail fast on unflushed logs, and don't write .pyc files into the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# PORT is read in two places that must agree: the entrypoint tells uvicorn what
# to listen on, and web_ui.py builds the URL it uses to call this same process.
# Setting it here keeps them in step; a host that injects its own PORT (App
# Runner does) overrides it and both still follow.
ENV PORT=8080

# Public demo mode: no name box, each visitor gets a random session id, so one
# visitor cannot read another's conversation. Override with -e PUBLIC_DEMO=0 to
# get the named-user page locally.
ENV PUBLIC_DEMO=1

# Interface language for the public demo. The knowledge base stays Chinese and
# the model answers in whatever language the visitor writes in, so this only
# changes the page's own wording and the rate-limit notices. Visitors to the
# public URL are mostly English speakers; locally the default (zh) applies.
ENV UI_LANG=en

# Gradio phones home for a version check on startup. Off: one less outbound
# call that can hang a cold start.
ENV GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

# Dependencies first, in their own layer: this layer is cached and only
# rebuilt when requirements.txt changes, not on every source edit.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Runtime state directories. The app writes here, so they must exist and be
# owned by the non-root user.
RUN mkdir -p conversations profiles knowledge \
    && chmod +x docker-entrypoint.sh \
    && adduser --disabled-password --gecos "" --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

ENTRYPOINT ["./docker-entrypoint.sh"]
